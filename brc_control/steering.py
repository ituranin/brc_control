import math
from dataclasses import dataclass


@dataclass
class ControllerConfig:
    # BEV geometry
    image_width: int = 384
    image_height: int = 384
    bev_range_m: float = 30.0

    # Lookahead [s]
    curvature_lookahead_time: float = 0.1
    lateral_lookahead_time: float = 0.30

    # PID: curvature correction [1/m]
    kp: float = 0.06
    ki: float = 0.0
    kd: float = 0.002
    integral_limit: float = 10.0

    # Twist limits
    max_yaw_rate: float = 1.5       # rad/s
    max_yaw_accel: float = 3.0      # rad/s^2

    # Longitudinal control
    max_speed: float = 10.0         # m/s
    min_speed: float = 1.0          # m/s
    max_lateral_accel: float = 2.0  # m/s^2


class CenterlineController:

    def __init__(self, config=None):

        self.cfg = config or ControllerConfig()

        self.pixel_scale = (
            self.cfg.bev_range_m / self.cfg.image_height
        )

        self.integral = 0.0
        self.previous_error = None
        self.previous_yaw_rate = 0.0

    # ---------------------------------------------
    # Pixel coordinates -> vehicle coordinates
    # ---------------------------------------------

    def pixels_to_meters(self, points):

        result = []

        for u, v in points:

            x = (
                u - self.cfg.image_width / 2.0
            ) * self.pixel_scale

            y = (
                self.cfg.image_height - v
            ) * self.pixel_scale

            result.append((x, y))

        return result

    # ---------------------------------------------
    # Three-point curvature
    # Positive = right, negative = left
    # ---------------------------------------------

    @staticmethod
    def calculate_curvature(p1, p2, p3):

        ax = p2[0] - p1[0]
        ay = p2[1] - p1[1]

        bx = p3[0] - p2[0]
        by = p3[1] - p2[1]

        a = math.hypot(ax, ay)
        b = math.hypot(bx, by)
        c = math.hypot(
            p3[0] - p1[0],
            p3[1] - p1[1]
        )

        denominator = a * b * c

        if denominator < 1e-9:
            return None

        cross = ax * by - ay * bx

        return -2.0 * cross / denominator

    def calculate_curvatures(self, points):

        curvatures = [None] * len(points)

        for i in range(1, len(points) - 1):

            curvatures[i] = self.calculate_curvature(
                points[i - 1],
                points[i],
                points[i + 1]
            )

        return curvatures

    # ---------------------------------------------
    # Cumulative distance
    # ---------------------------------------------

    @staticmethod
    def calculate_distances(points):

        distances = [0.0]

        for i in range(1, len(points)):

            dx = points[i][0] - points[i-1][0]
            dy = points[i][1] - points[i-1][1]

            distances.append(
                distances[-1] + math.hypot(dx, dy)
            )

        return distances

    # ---------------------------------------------
    # Project vehicle origin onto centerline
    # ---------------------------------------------

    @staticmethod
    def project_vehicle(points, distances):

        best_distance = float("inf")
        best_s = 0.0

        for i in range(len(points) - 1):

            p1 = points[i]
            p2 = points[i+1]

            dx = p2[0] - p1[0]
            dy = p2[1] - p1[1]

            length_sq = dx*dx + dy*dy

            if length_sq < 1e-12:
                continue

            t = -(
                p1[0]*dx + p1[1]*dy
            ) / length_sq

            t = max(0.0, min(1.0, t))

            px = p1[0] + t*dx
            py = p1[1] + t*dy

            distance = math.hypot(px, py)

            if distance < best_distance:

                best_distance = distance

                best_s = (
                    distances[i] +
                    t * math.sqrt(length_sq)
                )

        return best_s

    # ---------------------------------------------
    # Linear interpolation
    # ---------------------------------------------

    @staticmethod
    def interpolate(values, distances, target_s):

        valid = [
            (s, val)
            for s, val in zip(distances, values)
            if val is not None
        ]

        if not valid:
            return None

        if target_s <= valid[0][0]:
            return valid[0][1]

        if target_s >= valid[-1][0]:
            return valid[-1][1]

        for i in range(len(valid)-1):

            s1, v1 = valid[i]
            s2, v2 = valid[i+1]

            if s1 <= target_s <= s2:

                if s2 - s1 < 1e-9:
                    return v1

                t = (target_s-s1)/(s2-s1)

                return v1 + t*(v2-v1)

        return valid[-1][1]

    # ---------------------------------------------
    # PID: lateral error -> curvature correction
    # ---------------------------------------------

    def calculate_pid(self, error, dt):

        if dt <= 0:
            return 0.0

        self.integral += error * dt

        self.integral = max(
            -self.cfg.integral_limit,
            min(self.cfg.integral_limit, self.integral)
        )

        if self.previous_error is None:
            derivative = 0.0
        else:
            derivative = (
                error - self.previous_error
            ) / dt

        self.previous_error = error

        return (
            self.cfg.kp * error
            + self.cfg.ki * self.integral
            + self.cfg.kd * derivative
        )

    # ---------------------------------------------
    # Curvature-based speed control
    # ---------------------------------------------

    def calculate_target_speed(self, curvature):

        if abs(curvature) < 1e-6:
            return self.cfg.max_speed

        speed = math.sqrt(
            self.cfg.max_lateral_accel / abs(curvature)
        )

        return max(
            self.cfg.min_speed,
            min(self.cfg.max_speed, speed)
        )

    # ---------------------------------------------
    # Yaw rate limiter
    # ---------------------------------------------

    def limit_yaw_rate(self, target, dt):

        max_change = self.cfg.max_yaw_accel * dt

        difference = target - self.previous_yaw_rate

        difference = max(
            -max_change,
            min(max_change, difference)
        )

        result = self.previous_yaw_rate + difference

        result = max(
            -self.cfg.max_yaw_rate,
            min(self.cfg.max_yaw_rate, result)
        )

        self.previous_yaw_rate = result

        return result

    # ---------------------------------------------
    # Main controller
    # ---------------------------------------------

    def update(self, centerline_pixels, velocity_mps, dt):

        if dt <= 0:
            raise ValueError("dt must be positive")

        if len(centerline_pixels) < 3:
            raise ValueError("At least 3 points required")

        # 1. Pixel -> meters
        points = self.pixels_to_meters(
            centerline_pixels
        )

        # 2. Distances
        distances = self.calculate_distances(points)

        # 3. Vehicle position on centerline
        vehicle_s = self.project_vehicle(
            points, distances
        )

        # 4. Curvature
        curvatures = self.calculate_curvatures(points)

        speed = max(0.0, velocity_mps)

        # 5. First lookahead: curvature
        s_curve = (
            vehicle_s +
            speed * self.cfg.curvature_lookahead_time
        )

        curvature = self.interpolate(
            curvatures, distances, s_curve
        )

        if curvature is None:
            curvature = 0.0

        # 6. Second lookahead: lateral error
        s_lateral = (
            vehicle_s +
            speed * self.cfg.lateral_lookahead_time
        )

        lateral_error = self.interpolate(
            [p[0] for p in points],
            distances,
            s_lateral
        )

        if lateral_error is None:
            lateral_error = 0.0

        # 7. PID correction
        correction = self.calculate_pid(
            lateral_error, dt
        )

        corrected_curvature = (
            curvature + correction
        )

        # 8. Longitudinal target speed
        target_speed = 3.0#self.calculate_target_speed(
        #    curvature
        #)

        # 9. Twist angular.z = v * curvature
        yaw_rate_target = (
            -target_speed * corrected_curvature
        )

        # 10. Limit yaw rate and yaw acceleration
        yaw_rate = self.limit_yaw_rate(
            yaw_rate_target, dt
        )

        return {
            # ROS Twist commands
            "linear_x": target_speed,
            "angular_z": yaw_rate,

            # Debug values
            "curvature": curvature,
            "curvature_correction": correction,
            "corrected_curvature": corrected_curvature,
            "lateral_error_m": lateral_error,
            "yaw_rate_target": yaw_rate_target,
            "yaw_rate_command": yaw_rate,
            "lookahead_curvature_m": s_curve - vehicle_s,
            "lookahead_lateral_m": s_lateral - vehicle_s
        }

    def reset(self):

        self.integral = 0.0
        self.previous_error = None
        self.previous_yaw_rate = 0.0
