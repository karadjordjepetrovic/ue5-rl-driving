#pragma once

#include "CoreMinimal.h"

/**
 * Phase 6C: camera-LiDAR fusion, tracking and road-edge rays, on the CPU.
 * Same steps and thresholds as ml/fusion.py, ml/tracking.py and ml/road_rays.py (see those for the reasoning).
 *
 * Input per frame: the segmentation classes (a downsampled mask read back from the GPU), the LiDAR points of
 * the same frame and the camera / LiDAR poses. Output: tracked objects (cars, obstacles) with position,
 * velocity and distance, and a fan of road-edge rays.
 */

namespace DrivingSeg
{
	constexpr uint8 Background = 0, Road = 1, Car = 2, Obstacle = 3;
}

/** Road-edge map and rays (cm). Outside the class: an exported class can't have constexpr members (C2487). */
namespace DrivingRoadRays
{
	constexpr float Cell = 25.0f, XMax = 6000.0f, YMax = 4000.0f, MinRange = 400.0f, MaxRange = 6000.0f;
}

struct FDrivingPerceptionInput
{
	const uint8* Mask = nullptr;          // class per pixel, MaskW x MaskH, row-major, aligned with the (unjittered) camera image
	int32 MaskW = 0, MaskH = 0;
	float Focal = 0.0f;                   // focal length in mask pixels
	const TBitArray<>* Ego = nullptr;     // MaskW x MaskH, true = own car (not used); may be null
	FTransform CameraToWorld;             // UE camera: X forward, Y right, Z up
	FTransform LidarToWorld;
	const TArray<FVector3f>* Lidar = nullptr; // LiDAR hits in the LiDAR frame (cm)
	double Time = 0.0;                    // seconds, for the tracker's time step
};

struct FDrivingPerceivedObject
{
	int32 TrackId = -1;
	uint8 Class = DrivingSeg::Car;
	FVector2D PosWorld = FVector2D::ZeroVector;  // centroid of the visible points (cm)
	FVector2D VelWorld = FVector2D::ZeroVector;  // cm/s
	FVector Local = FVector::ZeroVector;         // centroid in the current LiDAR frame (cm)
	float Nearest = 0.0f;                        // top-down distance to the nearest point (cm); last measured if coasting
	int32 Points = 0;
	int32 Age = 0;
	bool bCoasting = false;                      // not seen this frame, position predicted
};

struct FDrivingPerceptionOutput
{
	TArray<FDrivingPerceivedObject> Objects;
	TArray<float> RayAnglesDeg;  // + = right
	TArray<float> RoadRays;      // cm, how far the road reaches along each angle (capped)
	int32 Detections = 0;        // this frame, before tracking
	int32 VisiblePoints = 0;
	bool bHaveGround = false;
	FTransform LidarToWorld;
	float Ms = 0.0f;
	int32 Frame = -1;
};

class DRIVINGRL_API FDrivingPerception
{
public:
	FDrivingPerception();
	void Reset();
	void Process(const FDrivingPerceptionInput& In, FDrivingPerceptionOutput& Out);

private:
	struct FDet
	{
		uint8 Class;
		FVector Centroid;   // LiDAR frame
		FVector World;
		float Nearest;
		int32 Points;
	};
	struct FTrack
	{
		int32 Id, Hits = 1, Misses = 0, Age = 1;
		uint8 Class;
		FVector2D Pos, Vel = FVector2D::ZeroVector, Pred;
		float Nearest;
		int32 Points;
		float Z;
	};

	void MakeObjects(uint8 Klass, const TArray<FVector>& P, const TArray<uint8>& Cls, const TArray<int32>& Visible, float Ground,
		const FTransform& LidarToWorld, TArray<FDet>& Out) const;
	float LocalGround(const TArray<FVector>& P, const TArray<uint8>& Cls, const TArray<int32>& Visible, const FVector& Centre) const;
	void Track(TArray<FDet>& Dets, float Dt, TArray<FDrivingPerceivedObject>& Out, const FTransform& LidarToWorld);
	void RoadRays(const FDrivingPerceptionInput& In, const TArray<FVector>& P, const TArray<uint8>& Cls, const TArray<int32>& Visible,
		FDrivingPerceptionOutput& Out);

	TArray<FTrack> Tracks;
	int32 NextId = 0;
	double LastTime = -1.0;
	TArray<uint8> Grid; // road-edge map: 0 unseen, 1 road, 2 not road
};
