#include "Perception/DrivingPerception.h"

#include "HAL/PlatformTime.h"

namespace
{
	constexpr float ClusterCell = 50.0f;   // cm, top-down grid for grouping points (ml/fusion.py cluster)
	constexpr int32 OcclusionCell = 6;     // mask pixels (12 at 1280x720)
	constexpr float RayStepDeg = 5.0f, RayHalfDeg = 40.0f;

	float Median(TArray<float>& V)
	{
		if (V.Num() == 0) return 0.0f;
		const int32 Mid = V.Num() / 2;
		// nth_element equivalent
		V.Sort();
		return V[Mid];
	}

	/** Connected components of occupied top-down cells (8-neighbourhood). */
	void Cluster(const TArray<FVector2D>& XY, TArray<int32>& Labels)
	{
		TMap<FIntPoint, TArray<int32>> Cells;
		for (int32 i = 0; i < XY.Num(); ++i)
		{
			Cells.FindOrAdd(FIntPoint(FMath::FloorToInt(XY[i].X / ClusterCell), FMath::FloorToInt(XY[i].Y / ClusterCell))).Add(i);
		}
		TMap<FIntPoint, int32> CellLabel;
		int32 N = 0;
		TArray<FIntPoint> Stack;
		for (const TPair<FIntPoint, TArray<int32>>& C : Cells)
		{
			if (CellLabel.Contains(C.Key)) continue;
			CellLabel.Add(C.Key, N);
			Stack.Reset();
			Stack.Add(C.Key);
			while (Stack.Num())
			{
				const FIntPoint K = Stack.Pop(EAllowShrinking::No);
				for (int32 dx = -1; dx <= 1; ++dx)
				{
					for (int32 dy = -1; dy <= 1; ++dy)
					{
						const FIntPoint Nb(K.X + dx, K.Y + dy);
						if (Cells.Contains(Nb) && !CellLabel.Contains(Nb))
						{
							CellLabel.Add(Nb, N);
							Stack.Add(Nb);
						}
					}
				}
			}
			++N;
		}
		Labels.SetNumUninitialized(XY.Num());
		for (const TPair<FIntPoint, TArray<int32>>& C : Cells)
		{
			const int32 L = CellLabel[C.Key];
			for (int32 i : C.Value) Labels[i] = L;
		}
	}
}

FDrivingPerception::FDrivingPerception()
{
	Grid.SetNumZeroed(int32(DrivingRoadRays::XMax / DrivingRoadRays::Cell) * int32(2 * DrivingRoadRays::YMax / DrivingRoadRays::Cell));
}

void FDrivingPerception::Reset()
{
	Tracks.Reset();
	LastTime = -1.0;
}

float FDrivingPerception::LocalGround(const TArray<FVector>& P, const TArray<uint8>& Cls, const TArray<int32>& Visible, const FVector& Centre) const
{
	TArray<float> Z;
	for (int32 i : Visible)
	{
		if (Cls[i] == DrivingSeg::Road && FMath::Abs(P[i].X - Centre.X) < 1000.0 && FMath::Abs(P[i].Y - Centre.Y) < 1000.0)
		{
			Z.Add(static_cast<float>(P[i].Z));
		}
	}
	return Z.Num() >= 5 ? Median(Z) : TNumericLimits<float>::Max(); // Max = road not seen there
}

void FDrivingPerception::MakeObjects(uint8 Klass, const TArray<FVector>& P, const TArray<uint8>& Cls, const TArray<int32>& Visible,
	float Ground, const FTransform& LidarToWorld, TArray<FDet>& Out) const
{
	TArray<int32> Sel;
	TArray<FVector2D> XY;
	for (int32 i : Visible)
	{
		if (Cls[i] == Klass)
		{
			Sel.Add(i);
			XY.Add(FVector2D(P[i].X, P[i].Y));
		}
	}
	if (Sel.Num() == 0) return;
	TArray<int32> Labels;
	Cluster(XY, Labels);
	const int32 NumLabels = FMath::Max(Labels) + 1;
	TArray<TArray<int32>> Members;
	Members.SetNum(NumLabels);
	for (int32 k = 0; k < Sel.Num(); ++k) Members[Labels[k]].Add(Sel[k]);

	for (const TArray<int32>& M : Members)
	{
		if (M.Num() == 0) continue;
		FVector Min(TNumericLimits<double>::Max()), Max(-TNumericLimits<double>::Max()), Sum(0.0);
		float Nearest = TNumericLimits<float>::Max();
		for (int32 i : M)
		{
			Min = Min.ComponentMin(P[i]);
			Max = Max.ComponentMax(P[i]);
			Sum += P[i];
			Nearest = FMath::Min(Nearest, static_cast<float>(FVector2D(P[i].X, P[i].Y).Size()));
		}
		const FVector Ext = Max - Min, Centroid = Sum / M.Num();
		const float Length = static_cast<float>(FMath::Max(Ext.X, Ext.Y)), Width = static_cast<float>(FMath::Min(Ext.X, Ext.Y));
		const float G = LocalGround(P, Cls, Visible, Centroid);
		const bool bOnGround = G == TNumericLimits<float>::Max() || Min.Z - G < 100.0;
		bool bOk;
		if (Klass == DrivingSeg::Car)
		{
			// Points on an object fall off ~1/range^2: a real car has >= ~40 at 10 m. Camera mistakes on walls and road
			// are sparser and shorter (ml/fusion.py make_objects).
			const float Density = M.Num() * FMath::Square(Nearest / 1000.0f);
			bOk = M.Num() >= 3 && Length >= 80.0f && Length <= 700.0f && Width <= 350.0f && Ext.Z <= 250.0 && bOnGround && Density >= 40.0f;
		}
		else
		{
			bOk = M.Num() >= 3 && Length <= 150.0f && Ext.Z <= 150.0 && bOnGround;
		}
		if (bOk)
		{
			Out.Add({ Klass, Centroid, LidarToWorld.TransformPositionNoScale(Centroid), Nearest, M.Num() });
		}
	}
}

void FDrivingPerception::Track(TArray<FDet>& Dets, float Dt, TArray<FDrivingPerceivedObject>& Out, const FTransform& LidarToWorld)
{
	// Alpha-beta tracker in world XY (ml/tracking.py): confirmed after 2 hits, one missed frame bridged, dropped after 3.
	constexpr float Alpha = 0.6f, Beta = 0.3f, Gate = 250.0f;
	for (FTrack& T : Tracks) T.Pred = T.Pos + T.Vel * Dt;

	struct FPair { float D; int32 Ti, Di; };
	TArray<FPair> Pairs;
	for (int32 t = 0; t < Tracks.Num(); ++t)
	{
		for (int32 d = 0; d < Dets.Num(); ++d)
		{
			if (Tracks[t].Class == Dets[d].Class)
			{
				Pairs.Add({ static_cast<float>((Tracks[t].Pred - FVector2D(Dets[d].World.X, Dets[d].World.Y)).Size()), t, d });
			}
		}
	}
	Pairs.Sort([](const FPair& A, const FPair& B) { return A.D < B.D; });
	TBitArray<> UsedT(false, Tracks.Num()), UsedD(false, Dets.Num());
	for (const FPair& Pr : Pairs)
	{
		FTrack& T = Tracks[Pr.Ti];
		// A new track has no velocity yet: allow it to have moved like a fast car (40 m/s) since it was seen.
		// Without this, at live frame rates (10-20 processed frames/s) moving cars restart every frame and never confirm.
		const float TrackGate = T.Hits < 2 ? Gate + 4000.0f * Dt : Gate + 0.5f * static_cast<float>(T.Vel.Size()) * Dt;
		if (UsedT[Pr.Ti] || UsedD[Pr.Di] || Pr.D > TrackGate) continue;
		UsedT[Pr.Ti] = true;
		UsedD[Pr.Di] = true;
		const FDet& D = Dets[Pr.Di];
		const FVector2D R = FVector2D(D.World.X, D.World.Y) - T.Pred;
		T.Pos = T.Pred + Alpha * R;
		// First match: take the velocity straight from the two positions; afterwards the alpha-beta update.
		T.Vel = T.Hits < 2 ? R / FMath::Max(Dt, 1e-3f) : T.Vel + Beta * R / FMath::Max(Dt, 1e-3f);
		if (T.Hits < 2) T.Pos = FVector2D(D.World.X, D.World.Y);
		T.Hits++;
		T.Misses = 0;
		T.Nearest = D.Nearest;
		T.Points = D.Points;
		T.Z = static_cast<float>(D.World.Z);
	}
	for (int32 t = 0; t < Tracks.Num(); ++t)
	{
		Tracks[t].Age++;
		if (!UsedT[t])
		{
			Tracks[t].Pos = Tracks[t].Pred;
			Tracks[t].Misses++;
		}
	}
	Tracks.RemoveAll([](const FTrack& T) { return T.Misses >= 3 || (T.Hits < 2 && T.Misses > 0); });
	for (int32 d = 0; d < Dets.Num(); ++d)
	{
		if (UsedD[d]) continue;
		FTrack& T = Tracks.AddDefaulted_GetRef();
		T.Id = NextId++;
		T.Class = Dets[d].Class;
		T.Pos = FVector2D(Dets[d].World.X, Dets[d].World.Y);
		T.Pred = T.Pos;
		T.Nearest = Dets[d].Nearest;
		T.Points = Dets[d].Points;
		T.Z = static_cast<float>(Dets[d].World.Z);
	}

	for (const FTrack& T : Tracks)
	{
		if (T.Hits < 2 || T.Misses > 1) continue;
		FDrivingPerceivedObject& O = Out.AddDefaulted_GetRef();
		O.TrackId = T.Id;
		O.Class = T.Class;
		O.PosWorld = T.Pos;
		O.VelWorld = T.Vel;
		O.Local = LidarToWorld.InverseTransformPositionNoScale(FVector(T.Pos.X, T.Pos.Y, T.Z));
		O.Nearest = T.Nearest;
		O.Points = T.Points;
		O.Age = T.Age;
		O.bCoasting = T.Misses > 0;
	}
}

void FDrivingPerception::RoadRays(const FDrivingPerceptionInput& In, const TArray<FVector>& P, const TArray<uint8>& Cls,
	const TArray<int32>& Visible, FDrivingPerceptionOutput& Out)
{
	// 1. Ground plane z = A + B (x - Mx) + C (y - My) (world) through the road points within 40 m (ml/road_rays.py ground_plane).
	TArray<FVector> W;
	for (int32 i : Visible)
	{
		if (Cls[i] == DrivingSeg::Road && FVector2D(P[i].X, P[i].Y).Size() < 4000.0)
		{
			W.Add(In.LidarToWorld.TransformPositionNoScale(P[i]));
		}
	}
	Out.RayAnglesDeg.Reset();
	Out.RoadRays.Reset();
	for (float A = -RayHalfDeg; A <= RayHalfDeg + 0.01f; A += RayStepDeg) Out.RayAnglesDeg.Add(A);
	if (W.Num() < 30)
	{
		Out.bHaveGround = false;
		Out.RoadRays.Init(DrivingRoadRays::MaxRange, Out.RayAnglesDeg.Num());
		return;
	}
	double Mx = 0, My = 0;
	for (const FVector& V : W) { Mx += V.X; My += V.Y; }
	Mx /= W.Num();
	My /= W.Num();
	double Sxx = 0, Sxy = 0, Syy = 0, Sx = 0, Sy = 0, Sz = 0, Sxz = 0, Syz = 0;
	for (const FVector& V : W)
	{
		const double X = V.X - Mx, Y = V.Y - My;
		Sx += X; Sy += Y; Sz += V.Z; Sxx += X * X; Sxy += X * Y; Syy += Y * Y; Sxz += X * V.Z; Syz += Y * V.Z;
	}
	const double N = W.Num();
	// Normal equations [N Sx Sy; Sx Sxx Sxy; Sy Sxy Syy] [A B C] = [Sz Sxz Syz], solved with Cramer's rule.
	auto Det3 = [](double a, double b, double c, double d, double e, double f, double g, double h, double i)
	{ return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g); };
	const double D = Det3(N, Sx, Sy, Sx, Sxx, Sxy, Sy, Sxy, Syy);
	if (FMath::Abs(D) < 1e-6)
	{
		Out.bHaveGround = false;
		Out.RoadRays.Init(DrivingRoadRays::MaxRange, Out.RayAnglesDeg.Num());
		return;
	}
	const double A = Det3(Sz, Sx, Sy, Sxz, Sxx, Sxy, Syz, Sxy, Syy) / D;
	const double B = Det3(N, Sz, Sy, Sx, Sxz, Sxy, Sy, Syz, Syy) / D;
	const double C = Det3(N, Sx, Sz, Sx, Sxx, Sxz, Sy, Sxy, Syz) / D;
	Out.bHaveGround = true;

	// 2. Every mask pixel along its camera ray to the plane -> top-down map in the LiDAR frame (1 road, 2 not road).
	const int32 NX = int32(DrivingRoadRays::XMax / DrivingRoadRays::Cell), NY = int32(2 * DrivingRoadRays::YMax / DrivingRoadRays::Cell);
	FMemory::Memzero(Grid.GetData(), Grid.Num());
	const FVector T = In.CameraToWorld.GetLocation();
	const float HalfW = In.MaskW * 0.5f, HalfH = In.MaskH * 0.5f;
	for (int32 v = 0; v < In.MaskH; ++v)
	{
		for (int32 u = 0; u < In.MaskW; ++u)
		{
			const int32 i = v * In.MaskW + u;
			if (In.Ego && (*In.Ego)[i]) continue;
			const FVector Dir = In.CameraToWorld.TransformVectorNoScale(FVector(1.0, (u + 0.5f - HalfW) / In.Focal, -(v + 0.5f - HalfH) / In.Focal));
			const double Den = Dir.Z - B * Dir.X - C * Dir.Y;
			if (FMath::Abs(Den) < 1e-6) continue;
			const double Tt = (A + B * (T.X - Mx) + C * (T.Y - My) - T.Z) / Den;
			if (Tt <= 0.0) continue;
			const FVector L = In.LidarToWorld.InverseTransformPositionNoScale(T + Tt * Dir);
			const int32 ix = FMath::FloorToInt(L.X / DrivingRoadRays::Cell), iy = FMath::FloorToInt((L.Y + DrivingRoadRays::YMax) / DrivingRoadRays::Cell);
			if (ix < 0 || ix >= NX || iy < 0 || iy >= NY) continue;
			uint8& G = Grid[ix * NY + iy];
			if (In.Mask[i] == DrivingSeg::Road) G = 1;
			else if (G == 0) G = 2;
		}
	}

	// 3. Rays: stop at the first of 4 not-road cells with no road between them; unseen cells neither count nor reset.
	for (float AngDeg : Out.RayAnglesDeg)
	{
		const float Ang = FMath::DegreesToRadians(AngDeg), Cx = FMath::Cos(Ang), Cy = FMath::Sin(Ang);
		float Dist = DrivingRoadRays::MaxRange, FirstX = DrivingRoadRays::MinRange;
		int32 Run = 0;
		for (float S = DrivingRoadRays::MinRange; S < DrivingRoadRays::MaxRange; S += DrivingRoadRays::Cell)
		{
			const int32 ix = FMath::FloorToInt(S * Cx / DrivingRoadRays::Cell), iy = FMath::FloorToInt((S * Cy + DrivingRoadRays::YMax) / DrivingRoadRays::Cell);
			if (ix < 0 || ix >= NX || iy < 0 || iy >= NY) { Dist = S; break; }
			const uint8 G = Grid[ix * NY + iy];
			if (G == 2) Run++;
			else if (G == 1) Run = 0;
			if (Run >= 4) { Dist = FirstX; break; }
			if (G == 2 && Run == 1) FirstX = S;
		}
		Out.RoadRays.Add(Dist);
	}
}

void FDrivingPerception::Process(const FDrivingPerceptionInput& In, FDrivingPerceptionOutput& Out)
{
	const double T0 = FPlatformTime::Seconds();
	Out.Objects.Reset();
	Out.LidarToWorld = In.LidarToWorld;
	if (!In.Mask || !In.Lidar || In.MaskW <= 0 || In.MaskH <= 0) return;

	// 1. Visible points: LiDAR -> camera image, not on the own car, not hidden behind a closer point (ml/fusion.py).
	const TArray<FVector3f>& L = *In.Lidar;
	TArray<FVector> P;
	P.SetNumUninitialized(L.Num());
	struct FCand { int32 I, Pix, CellIdx; float Depth; };
	TArray<FCand> Cand;
	const int32 CW = In.MaskW / OcclusionCell + 1, CH = In.MaskH / OcclusionCell + 1;
	TArray<float> Near;
	Near.Init(TNumericLimits<float>::Max(), CW * CH);
	for (int32 i = 0; i < L.Num(); ++i)
	{
		P[i] = FVector(L[i]);
		const FVector C = In.CameraToWorld.InverseTransformPositionNoScale(In.LidarToWorld.TransformPositionNoScale(P[i]));
		if (C.X <= 10.0) continue;
		const float U = In.MaskW * 0.5f + In.Focal * static_cast<float>(C.Y / C.X);
		const float V = In.MaskH * 0.5f - In.Focal * static_cast<float>(C.Z / C.X);
		if (U < 0 || V < 0 || U >= In.MaskW || V >= In.MaskH) continue;
		const int32 ui = int32(U), vi = int32(V), Pix = vi * In.MaskW + ui;
		if (In.Ego && (*In.Ego)[Pix]) continue;
		const int32 OccIdx = (vi / OcclusionCell) * CW + ui / OcclusionCell;
		Cand.Add({ i, Pix, OccIdx, static_cast<float>(C.X) });
		Near[OccIdx] = FMath::Min(Near[OccIdx], static_cast<float>(C.X));
	}
	TArray<uint8> Cls;
	Cls.Init(DrivingSeg::Background, L.Num());
	TArray<int32> Visible;
	for (const FCand& C : Cand)
	{
		if (C.Depth <= Near[C.CellIdx] * 1.05f + 50.0f)
		{
			Visible.Add(C.I);
			Cls[C.I] = In.Mask[C.Pix]; // 2. the camera's class at that pixel
		}
	}
	Out.VisiblePoints = Visible.Num();

	// Ground near the car: median height of road points within 25 m.
	TArray<float> Z;
	for (int32 i : Visible)
	{
		if (Cls[i] == DrivingSeg::Road && FVector2D(P[i].X, P[i].Y).Size() < 2500.0) Z.Add(static_cast<float>(P[i].Z));
	}
	const float Ground = Z.Num() > 20 ? Median(Z) : -180.0f;

	// 3. Objects, 4. tracking.
	TArray<FDet> Dets;
	MakeObjects(DrivingSeg::Car, P, Cls, Visible, Ground, In.LidarToWorld, Dets);
	MakeObjects(DrivingSeg::Obstacle, P, Cls, Visible, Ground, In.LidarToWorld, Dets);
	Out.Detections = Dets.Num();
	const float Dt = LastTime < 0.0 ? 1.0f / 30.0f : static_cast<float>(FMath::Clamp(In.Time - LastTime, 1e-3, 0.5));
	if (LastTime >= 0.0 && In.Time - LastTime > 0.5) Reset(); // long gap (paused, respawn): start over
	LastTime = In.Time;
	Track(Dets, Dt, Out.Objects, In.LidarToWorld);

	// 5. Road-edge rays.
	RoadRays(In, P, Cls, Visible, Out);
	Out.Ms = static_cast<float>((FPlatformTime::Seconds() - T0) * 1000.0);
}
