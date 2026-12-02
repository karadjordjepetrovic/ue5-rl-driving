#pragma once

#include "CoreMinimal.h"
#include "WheeledVehiclePawn.h"
#include "DrivingPawn.generated.h"

class USpringArmComponent;
class UCameraComponent;
class UChaosWheeledVehicleMovementComponent;
class UStaticMeshComponent;

/**
 * The car every driver (scripted baseline, RL policy, human recording) controls.
 * Fully configured in C++: mesh, anim class, wheels, engine, transmission.
 * Cars ignore each other (Vehicle channel), as in the tutorial.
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

protected:
	virtual void Tick(float DeltaSeconds) override;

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
};
