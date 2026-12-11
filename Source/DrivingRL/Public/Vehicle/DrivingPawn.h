#pragma once

#include "CoreMinimal.h"
#include "WheeledVehiclePawn.h"
#include "Baseline/PurePursuit.h"
#include "DrivingPawn.generated.h"

class USpringArmComponent;
class UCameraComponent;
class UChaosWheeledVehicleMovementComponent;
class UStaticMeshComponent;
class URaySensorComponent;
class ATrackSpline;

/** Car-to-car contact since the last ClearCarContact() (worst one if several). */
struct FCarContact
{
	/** Touching another car at any time during the step (also sustained contact). */
	bool bHit = false;
	/** We drove into them (our approach speed >= theirs), e.g. rear-ending. */
	bool bAtFault = false;
	/** Closing speed at contact, cm/s (worst of the step). */
	float ImpactSpeed = 0.0f;

	/** A NEW collision started this step (not just still touching from before). */
	bool bNewCollision = false;
	bool bNewAtFault = false;
	/** Closing speed of the new collision, from velocities BEFORE the physics step resolved it, cm/s. */
	float NewImpactSpeed = 0.0f;
};

/**
 * The car every driver (scripted baseline, RL policy, human recording) controls.
 * Fully configured in C++: mesh, anim class, wheels, engine, transmission.
 * By default cars ignore each other (Vehicle channel), as in the tutorial; SetCarCollision(true) turns that on.
 */
UCLASS()
class DRIVINGRL_API ADrivingPawn : public AWheeledVehiclePawn
{
	GENERATED_BODY()

public:
	ADrivingPawn();

	/**
	 * Single entry point for all drivers.
	 * Steer in [-1, 1]. ThrottleBrake in [-1, 1]: > 0 is throttle, <= 0 is brake (tutorial mapping).
	 */
	void ApplyControls(float Steer, float ThrottleBrake);

	/** Teleport with physics reset and zeroed inputs. */
	void ResetToTransform(const FTransform& NewTransform);

	/** Signed forward speed in cm/s. */
	float GetForwardSpeed() const;

	float GetWheelBase() const { return WheelBase; }

	/** Last values passed to ApplyControls (after clamping). */
	float GetLastSteer() const { return LastSteer; }
	float GetLastThrottleBrake() const { return LastThrottleBrake; }

	UChaosWheeledVehicleMovementComponent* GetChaosMovement() const;

	// --- Speed limit ("engine size"): throttle fades out near the limit. Hidden from the policy.

	/** cm/s; 0 = no limit. */
	void SetSpeedLimit(float InSpeedLimit) { SpeedLimit = InSpeedLimit; }
	float GetSpeedLimit() const { return SpeedLimit; }

	// --- Sensors

	URaySensorComponent* GetRaySensor() const { return RaySensor; }

	/** Second sensor, used by a teacher policy while recording (it may use a different ray layout than the student). */
	URaySensorComponent* GetTeacherRaySensor() const { return TeacherRaySensor; }

	// --- Car-to-car collisions

	/** true = cars collide with each other, false = they pass through (tutorial). */
	void SetCarCollision(bool bEnabled);

	const FCarContact& GetCarContact() const { return Contact; }
	void ClearCarContact() { Contact = FCarContact(); }

	/** Separate collisions so far (contacts less than 0.5 s apart count once). */
	int32 GetNumCollisions() const { return NumCollisions; }
	int32 GetNumAtFaultCollisions() const { return NumAtFaultCollisions; }

	/** World time of the last car-to-car contact (very negative if never). */
	double GetLastHitTime() const { return LastHitTime; }

	/** How long we have been touching another car without a break (0 if not touching). */
	float GetContactDuration() const;

	/** Velocity at the start of this frame, before physics; used for impact speeds (hit events see post-impact velocity). */
	FVector GetPreStepVelocity() const { return PreStepVelocity; }

	// --- Autopilot (traffic cars): pure pursuit every frame

	void SetAutopilot(ATrackSpline* InTrack, const FPurePursuitSettings& InSettings);
	void ClearAutopilot() { AutopilotTrack = nullptr; }
	bool HasAutopilot() const { return AutopilotTrack != nullptr; }

protected:
	virtual void BeginPlay() override;
	virtual void Tick(float DeltaSeconds) override;

	UFUNCTION()
	void OnBodyHit(UPrimitiveComponent* HitComponent, AActor* OtherActor, UPrimitiveComponent* OtherComp, FVector NormalImpulse, const FHitResult& Hit);

	UPROPERTY(VisibleAnywhere, Category = "Sensors")
	TObjectPtr<URaySensorComponent> RaySensor;

	UPROPERTY(VisibleAnywhere, Category = "Sensors")
	TObjectPtr<URaySensorComponent> TeacherRaySensor;

	// Visuals: the skeletal mesh only carries physics and wheel bones;
	// the visible car is these static meshes (same as the template Blueprint).
	UPROPERTY(VisibleAnywhere, Category = "Visuals")
	TObjectPtr<UStaticMeshComponent> ChassisMain;

	UPROPERTY(VisibleAnywhere, Category = "Visuals")
	TObjectPtr<UStaticMeshComponent> ChassisGlass;

	UPROPERTY(VisibleAnywhere, Category = "Visuals")
	TArray<TObjectPtr<UStaticMeshComponent>> Wheels;

	UPROPERTY(VisibleAnywhere, Category = "Camera")
	TObjectPtr<USpringArmComponent> SpringArm;

	UPROPERTY(VisibleAnywhere, Category = "Camera")
	TObjectPtr<UCameraComponent> Camera;

	/** Front-to-rear axle distance, used by the pure-pursuit baseline. */
	UPROPERTY(EditAnywhere, Category = "Vehicle", meta = (Units = "cm"))
	float WheelBase = 270.0f;

private:
	float LastSteer = 0.0f;
	float LastThrottleBrake = 0.0f;
	float SpeedLimit = 0.0f;

	FCarContact Contact;
	int32 NumCollisions = 0;
	int32 NumAtFaultCollisions = 0;
	double LastHitTime = -1000.0;
	FVector PreStepVelocity = FVector::ZeroVector;
	double ContactStartTime = -1000.0;

	UPROPERTY(Transient)
	TObjectPtr<ATrackSpline> AutopilotTrack;

	FPurePursuitSettings AutopilotSettings;
};
