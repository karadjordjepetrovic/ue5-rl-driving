#include "Vehicle/DrivingPawn.h"
#include "Vehicle/DrivingWheels.h"
#include "Sensors/RaySensorComponent.h"
#include "Track/TrackSpline.h"
#include "DrivingRL.h"

#include "ChaosWheeledVehicleMovementComponent.h"
#include "Components/SkeletalMeshComponent.h"
#include "GameFramework/SpringArmComponent.h"
#include "Camera/CameraComponent.h"
#include "Curves/CurveFloat.h"
#include "Animation/AnimInstance.h"
#include "Engine/SkeletalMesh.h"
#include "Engine/StaticMesh.h"
#include "Components/StaticMeshComponent.h"
#include "UObject/ConstructorHelpers.h"

ADrivingPawn::ADrivingPawn()
{
	PrimaryActorTick.bCanEverTick = true;

	// Template assets (assets only, no Blueprint logic).
	static ConstructorHelpers::FObjectFinder<USkeletalMesh> MeshFinder(TEXT("/Game/Vehicles/SportsCar/SKM_SportsCar.SKM_SportsCar"));
	static ConstructorHelpers::FClassFinder<UAnimInstance> AnimFinder(TEXT("/Game/Vehicles/SportsCar/ABP_SportsCar"));
	static ConstructorHelpers::FObjectFinder<UStaticMesh> BodyFinder(TEXT("/Game/Vehicles/SportsCar/SM_SportsCar.SM_SportsCar"));
	static ConstructorHelpers::FObjectFinder<UStaticMesh> GlassFinder(TEXT("/Game/Vehicles/SportsCar/SM_SportsCar_Glass.SM_SportsCar_Glass"));
	static ConstructorHelpers::FObjectFinder<UStaticMesh> WheelFinder(TEXT("/Game/Vehicles/SportsCar/SM_SportsCar_Wheel.SM_SportsCar_Wheel"));
	static ConstructorHelpers::FObjectFinder<UCurveFloat> TorqueFinder(TEXT("/Game/VehicleTemplate/Blueprints/SportsCar/FC_SportsCar_Torque.FC_SportsCar_Torque"));

	USkeletalMeshComponent* Body = GetMesh();
	if (MeshFinder.Succeeded())
	{
		Body->SetSkeletalMeshAsset(MeshFinder.Object);
	}
	if (AnimFinder.Succeeded())
	{
		Body->SetAnimInstanceClass(AnimFinder.Class);
	}
	Body->SetSimulatePhysics(true);
	Body->SetCollisionProfileName(FName("Vehicle"));
	Body->SetCollisionResponseToChannel(ECC_Vehicle, ECR_Ignore); // cars pass through each other (SetCarCollision)
	Body->SetNotifyRigidBodyCollision(true); // hit events, for car-to-car contact tracking

	RaySensor = CreateDefaultSubobject<URaySensorComponent>(TEXT("RaySensor"));
	TeacherRaySensor = CreateDefaultSubobject<URaySensorComponent>(TEXT("TeacherRaySensor"));

	// Visible meshes, attached like in BP_SportsCar_Pawn. Purely visual: no collision.
	auto MakeVisual = [this, Body](const TCHAR* Name, UStaticMesh* InMesh, FName Bone, const FRotator& Rotation)
	{
		UStaticMeshComponent* Comp = CreateDefaultSubobject<UStaticMeshComponent>(Name);
		Comp->SetupAttachment(Body, Bone);
		Comp->SetStaticMesh(InMesh);
		Comp->SetRelativeRotation(Rotation);
		Comp->SetCollisionEnabled(ECollisionEnabled::NoCollision);
		Comp->SetGenerateOverlapEvents(false);
		return Comp;
	};

	ChassisMain = MakeVisual(TEXT("Chassis_Main"), BodyFinder.Object, NAME_None, FRotator::ZeroRotator);
	ChassisGlass = MakeVisual(TEXT("Chassis_Glass"), GlassFinder.Object, NAME_None, FRotator::ZeroRotator);

	// Wheel rotations read from BP_SportsCar_Pawn: left -90 yaw, right +90 yaw.
	Wheels.Add(MakeVisual(TEXT("Wheel_FL"), WheelFinder.Object, FName("Phys_Wheel_FL"), FRotator(0.0f, -90.0f, 0.0f)));
	Wheels.Add(MakeVisual(TEXT("Wheel_FR"), WheelFinder.Object, FName("Phys_Wheel_FR"), FRotator(0.0f, 90.0f, 0.0f)));
	Wheels.Add(MakeVisual(TEXT("Wheel_BL"), WheelFinder.Object, FName("Phys_Wheel_BL"), FRotator(0.0f, -90.0f, 0.0f)));
	Wheels.Add(MakeVisual(TEXT("Wheel_BR"), WheelFinder.Object, FName("Phys_Wheel_BR"), FRotator(0.0f, 90.0f, 0.0f)));

	// Chase camera, for watching a car.
	SpringArm = CreateDefaultSubobject<USpringArmComponent>(TEXT("SpringArm"));
	SpringArm->SetupAttachment(Body);
	SpringArm->TargetArmLength = 650.0f;
	SpringArm->SocketOffset.Z = 150.0f;
	SpringArm->bDoCollisionTest = false;
	SpringArm->bInheritPitch = false;
	SpringArm->bInheritRoll = false;
	SpringArm->bEnableCameraRotationLag = true;
	SpringArm->CameraRotationLagSpeed = 2.0f;

	Camera = CreateDefaultSubobject<UCameraComponent>(TEXT("Camera"));
	Camera->SetupAttachment(SpringArm);

	// Vehicle setup: same values as the template sports car.
	UChaosWheeledVehicleMovementComponent* Move = GetChaosMovement();

	// Spawned agents have no Controller; without this, Chaos ignores all inputs.
	Move->SetRequiresControllerForInputs(false);

	Move->ChassisHeight = 144.0f;
	Move->DragCoefficient = 0.31f;
	Move->bLegacyWheelFrictionPosition = true;

	Move->WheelSetups.SetNum(4);
	Move->WheelSetups[0].WheelClass = UDrivingWheelFront::StaticClass();
	Move->WheelSetups[0].BoneName = FName("Phys_Wheel_FL");
	Move->WheelSetups[1].WheelClass = UDrivingWheelFront::StaticClass();
	Move->WheelSetups[1].BoneName = FName("Phys_Wheel_FR");
	Move->WheelSetups[2].WheelClass = UDrivingWheelRear::StaticClass();
	Move->WheelSetups[2].BoneName = FName("Phys_Wheel_BL");
	Move->WheelSetups[3].WheelClass = UDrivingWheelRear::StaticClass();
	Move->WheelSetups[3].BoneName = FName("Phys_Wheel_BR");

	if (TorqueFinder.Succeeded())
	{
		Move->EngineSetup.TorqueCurve.ExternalCurve = TorqueFinder.Object;
	}
	Move->EngineSetup.MaxTorque = 750.0f;
	Move->EngineSetup.MaxRPM = 7000.0f;
	Move->EngineSetup.EngineIdleRPM = 900.0f;
	Move->EngineSetup.EngineBrakeEffect = 0.2f;
	Move->EngineSetup.EngineRevUpMOI = 5.0f;
	Move->EngineSetup.EngineRevDownRate = 600.0f;

	Move->TransmissionSetup.bUseAutomaticGears = true;
	Move->TransmissionSetup.bUseAutoReverse = true;
	Move->TransmissionSetup.FinalRatio = 2.81f;
	Move->TransmissionSetup.ChangeUpRPM = 6000.0f;
	Move->TransmissionSetup.ChangeDownRPM = 2000.0f;
	Move->TransmissionSetup.GearChangeTime = 0.2f;
	Move->TransmissionSetup.TransmissionEfficiency = 0.9f;
	Move->TransmissionSetup.ForwardGearRatios = { 4.25f, 2.52f, 1.66f, 1.22f, 1.0f };
	Move->TransmissionSetup.ReverseGearRatios = { 4.04f };

	Move->SteeringSetup.SteeringType = ESteeringType::Ackermann;
	Move->SteeringSetup.AngleRatio = 0.7f;
}

UChaosWheeledVehicleMovementComponent* ADrivingPawn::GetChaosMovement() const
{
	return CastChecked<UChaosWheeledVehicleMovementComponent>(GetVehicleMovement());
}

void ADrivingPawn::BeginPlay()
{
	Super::BeginPlay();
	// Again now that the physics bodies exist (the skeletal mesh applies it to every body).
	GetMesh()->SetNotifyRigidBodyCollision(true);
	GetMesh()->OnComponentHit.AddDynamic(this, &ADrivingPawn::OnBodyHit);
}

void ADrivingPawn::SetCarCollision(bool bEnabled)
{
	GetMesh()->SetCollisionResponseToChannel(ECC_Vehicle, bEnabled ? ECR_Block : ECR_Ignore);
}

void ADrivingPawn::OnBodyHit(UPrimitiveComponent* HitComponent, AActor* OtherActor, UPrimitiveComponent* OtherComp, FVector NormalImpulse, const FHitResult& Hit)
{
	const ADrivingPawn* Other = Cast<ADrivingPawn>(OtherActor);
	if (!Other || Other == this)
	{
		return;
	}

	// Blame: who was moving towards whom. Rear-ending someone = our fault; being rear-ended = not.
	// Hit events arrive after the solver has already changed the velocities, so use the pre-step ones.
	const FVector ToOther = (Other->GetActorLocation() - GetActorLocation()).GetSafeNormal2D();
	const float MyApproach = static_cast<float>(FVector::DotProduct(PreStepVelocity, ToOther));
	const float TheirApproach = static_cast<float>(FVector::DotProduct(Other->GetPreStepVelocity(), -ToOther));
	const float Impact = FMath::Max(0.0f, MyApproach + TheirApproach);
	const bool bAtFault = MyApproach >= TheirApproach;

	if (!Contact.bHit || Impact > Contact.ImpactSpeed)
	{
		Contact.ImpactSpeed = Impact;
		Contact.bAtFault = bAtFault;
	}
	Contact.bHit = true;

	// Hit events fire every physics step while touching: a new collision only after 0.5 s without contact.
	const double Now = GetWorld()->GetTimeSeconds();
	if (Now - LastHitTime > 0.5)
	{
		++NumCollisions;
		NumAtFaultCollisions += bAtFault ? 1 : 0;
		if (!Contact.bNewCollision || Impact > Contact.NewImpactSpeed)
		{
			Contact.NewImpactSpeed = Impact;
			Contact.bNewAtFault = bAtFault;
		}
		Contact.bNewCollision = true;
		ContactStartTime = Now;
	}
	LastHitTime = Now;
}

float ADrivingPawn::GetContactDuration() const
{
	const double Now = GetWorld()->GetTimeSeconds();
	// Hit events arrive every physics step while touching; a short gap means contact ended.
	return (Now - LastHitTime < 0.2) ? static_cast<float>(Now - ContactStartTime) : 0.0f;
}

void ADrivingPawn::SetAutopilot(ATrackSpline* InTrack, const FPurePursuitSettings& InSettings)
{
	AutopilotTrack = InTrack;
	AutopilotSettings = InSettings;
}

void ADrivingPawn::Tick(float DeltaSeconds)
{
	Super::Tick(DeltaSeconds);

	// Pawns tick before physics (TG_PrePhysics): this is the velocity going into this frame's collisions.
	PreStepVelocity = GetVelocity();

	if (AutopilotTrack)
	{
		const FDriveCommand Cmd = PurePursuit::Compute(*this, *AutopilotTrack, AutopilotSettings);
		ApplyControls(Cmd.Steer, Cmd.ThrottleBrake);
	}

	// Speed limiter, every frame: throttle fades to 0 over the last 3 m/s below the limit (no braking).
	if (SpeedLimit > 0.0f && LastThrottleBrake > 0.0f)
	{
		const float Headroom = FMath::Clamp((SpeedLimit - GetForwardSpeed()) / 300.0f, 0.0f, 1.0f);
		GetChaosMovement()->SetThrottleInput(LastThrottleBrake * Headroom);
	}

	// Same as the template: damp spin while airborne.
	GetMesh()->SetAngularDamping(GetChaosMovement()->IsMovingOnGround() ? 0.0f : 3.0f);
}

void ADrivingPawn::ApplyControls(float Steer, float ThrottleBrake)
{
	UChaosWheeledVehicleMovementComponent* Move = GetChaosMovement();

	LastSteer = FMath::Clamp(Steer, -1.0f, 1.0f);
	Move->SetSteeringInput(LastSteer);

	const float TB = FMath::Clamp(ThrottleBrake, -1.0f, 1.0f);
	LastThrottleBrake = TB;
	if (TB > 0.0f)
	{
		Move->SetThrottleInput(TB);
		Move->SetBrakeInput(0.0f);
	}
	else
	{
		Move->SetThrottleInput(0.0f);
		Move->SetBrakeInput(-TB);
	}
}

void ADrivingPawn::ResetToTransform(const FTransform& NewTransform)
{
	SetActorTransform(NewTransform, false, nullptr, ETeleportType::TeleportPhysics);

	GetMesh()->SetPhysicsLinearVelocity(FVector::ZeroVector);
	GetMesh()->SetPhysicsAngularVelocityInDegrees(FVector::ZeroVector);

	ApplyControls(0.0f, 0.0f);
	ClearCarContact();
	LastHitTime = -1000.0;
	ContactStartTime = -1000.0;
}

float ADrivingPawn::GetForwardSpeed() const
{
	return GetChaosMovement()->GetForwardSpeed();
}
