
import math
from dataclasses import dataclass


@dataclass
class ControllerConfig:
    # BEV geometry
    image_width: int = 384
    image_height: int = 384
    bev_range_m: float = 30.0

    # Lookahead [s]
    curvature_lookahead_time: float = 0.2
    lateral_lookahead_time: float = 0.6
    orientation_lookahead_time: float = 0.9

    # Lateral PID: curvature correction [1/m]
    kp: float = 0.09
    ki: float = 0.0
    kd: float = 0.002
    integral_limit: float = 10.0

    # Orientation PID: curvature correction [1/m]
    # Start with P only; tune gradually.
    kp_orientation: float = 0.0
    ki_orientation: float = 0.0
    kd_orientation: float = 0.0
    orientation_integral_limit: float = 1.0

    # Twist limits
    max_yaw_rate: float = 1.5       # rad/s
    max_yaw_accel: float = 3.0      # rad/s^2

    # Longitudinal control
    max_speed: float = 20.0         # m/s
    min_speed: float = 2.78        # m/s
    max_lateral_accel: float = 2.0  # m/s^2


class CenterlineController:

    def __init__(self, config=None):

        self.cfg = config or ControllerConfig()

        self.pixel_scale = (
            self.cfg.bev_range_m / self.cfg.image_height
        )

        # Lateral PID state
        self.integral = 0.0
        self.previous_error = None

        # Orientation PID state
        self.orientation_integral = 0.0
        self.previous_orientation_error = None

        # Yaw-rate limiter state
        self.previous_yaw_rate = 0.0

    # ---------------------------------------------
    # Utility functions
    # ---------------------------------------------

    @staticmethod
    def clamp(value, lower, upper):
        return max(lower, min(upper, value))

    @staticmethod
    def wrap_angle(angle):
        """Wrap angle to [-pi, pi]."""
        return math.atan2(math.sin(angle), math.cos(angle))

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

            dx = points[i][0] - points[i - 1][0]
            dy = points[i][1] - points[i - 1][1]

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
            p2 = points[i + 1]

            dx = p2[0] - p1[0]
            dy = p2[1] - p1[1]

            length_sq = dx * dx + dy * dy

            if length_sq < 1e-12:
                continue

            t = -(
                p1[0] * dx + p1[1] * dy
            ) / length_sq

            t = max(0.0, min(1.0, t))

            px = p1[0] + t * dx
            py = p1[1] + t * dy

            distance = math.hypot(px, py)

            if distance < best_distance:

                best_distance = distance

                best_s = (
                    distances[i]
                    + t * math.sqrt(length_sq)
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

        for i in range(len(valid) - 1):

            s1, v1 = valid[i]
            s2, v2 = valid[i + 1]

            if s1 <= target_s <= s2:

                if s2 - s1 < 1e-9:
                    return v1

                t = (target_s - s1) / (s2 - s1)

                return v1 + t * (v2 - v1)

        return valid[-1][1]

    # ---------------------------------------------
    # Orientation at a given distance along path
    # ---------------------------------------------

    @staticmethod
    def calculate_path_heading(points, distances, target_s):
        """
        Calculate the tangent heading of the centerline.

        Coordinate convention:
            x positive = right
            y positive = forward

        Heading convention:
            0 rad       = straight ahead
            positive    = right
            negative    = left

        The heading is calculated from the segment containing target_s.
        """

        if len(points) < 2:
            return 0.0

        # Find the segment containing the target distance.
        for i in range(len(points) - 1):

            if distances[i] <= target_s <= distances[i + 1]:

                dx = points[i + 1][0] - points[i][0]
                dy = points[i + 1][1] - points[i][1]

                if math.hypot(dx, dy) < 1e-9:
                    continue

                return math.atan2(dx, dy)

        # If target is beyond the path, use the last valid segment.
        if target_s > distances[-1]:
            indices = range(len(points) - 2, -1, -1)
        else:
            indices = range(len(points) - 1)

        for i in indices:

            dx = points[i + 1][0] - points[i][0]
            dy = points[i + 1][1] - points[i][1]

            if math.hypot(dx, dy) >= 1e-9:
                return math.atan2(dx, dy)

        return 0.0

    # ---------------------------------------------
    # Generic PID
    # ---------------------------------------------

    def calculate_pid(
        self,
        error,
        dt,
        kp,
        ki,
        kd,
        integral,
        previous_error,
        integral_limit,
        angular_error=False
    ):
        """
        PID output is interpreted as curvature correction [1/m].

        For orientation PID, angular_error=True ensures that
        the derivative handles angle wrapping correctly.
        """

        if dt <= 0.0:
            return 0.0, integral, previous_error

        # Integral
        integral += error * dt

        integral = self.clamp(
            integral,
            -integral_limit,
            integral_limit
        )

        # Derivative
        if previous_error is None:
            derivative = 0.0

        else:
            delta_error = error - previous_error

            if angular_error:
                delta_error = self.wrap_angle(delta_error)

            derivative = delta_error / dt

        output = (
            kp * error
            + ki * integral
            + kd * derivative
        )

        return output, integral, error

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

        difference = self.clamp(
            difference,
            -max_change,
            max_change
        )

        result = self.previous_yaw_rate + difference

        result = self.clamp(
            result,
            -self.cfg.max_yaw_rate,
            self.cfg.max_yaw_rate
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
        points = self.pixels_to_meters(centerline_pixels)

        # 2. Cumulative distances
        distances = self.calculate_distances(points)

        if distances[-1] < 1e-9:
            raise ValueError("Centerline has zero length")

        # 3. Project vehicle onto centerline
        vehicle_s = self.project_vehicle(points, distances)

        # 4. Calculate curvature along centerline
        curvatures = self.calculate_curvatures(points)

        speed = max(0.0, velocity_mps)

        # =============================================
        # COMPONENT 1: CURVATURE FEEDFORWARD
        # =============================================

        s_curve = (
            vehicle_s
            + speed * self.cfg.curvature_lookahead_time
        )

        curvature = self.interpolate(
            curvatures,
            distances,
            s_curve
        )

        if curvature is None:
            curvature = 0.0

        # =============================================
        # COMPONENT 2: LATERAL PID
        # =============================================

        s_lateral = (
            vehicle_s
            + speed * self.cfg.lateral_lookahead_time
        )

        lateral_error = self.interpolate(
            [p[0] for p in points],
            distances,
            s_lateral
        )

        if lateral_error is None:
            lateral_error = 0.0

        lateral_correction, self.integral, (
            self.previous_error
        ) = self.calculate_pid(
            error=lateral_error,
            dt=dt,
            kp=self.cfg.kp,
            ki=self.cfg.ki,
            kd=self.cfg.kd,
            integral=self.integral,
            previous_error=self.previous_error,
            integral_limit=self.cfg.integral_limit
        )

        # =============================================
        # COMPONENT 3: ORIENTATION PID
        # =============================================

        s_orientation = (
            vehicle_s
            + speed * self.cfg.orientation_lookahead_time
        )

        # Desired tangent heading at orientation target.
        target_heading = self.calculate_path_heading(
            points,
            distances,
            s_orientation
        )

        # Points are expressed in vehicle coordinates,
        # so current vehicle heading is zero.
        current_heading = 0.0

        orientation_error = self.wrap_angle(
            target_heading - current_heading
        )

        orientation_correction, self.orientation_integral, (
            self.previous_orientation_error
        ) = self.calculate_pid(
            error=orientation_error,
            dt=dt,
            kp=self.cfg.kp_orientation,
            ki=self.cfg.ki_orientation,
            kd=self.cfg.kd_orientation,
            integral=self.orientation_integral,
            previous_error=self.previous_orientation_error,
            integral_limit=self.cfg.orientation_integral_limit,
            angular_error=True
        )

        # =============================================
        # COMBINE ALL THREE COMPONENTS
        # =============================================

        corrected_curvature = (
            curvature
            + lateral_correction
            + orientation_correction
        )

        # =============================================
        # LONGITUDINAL CONTROL
        # =============================================

        target_speed = 3.0#self.calculate_target_speed(curvature)

        # Do not command more than the supplied current speed.
        # Remove this minimum if velocity_mps is not actual speed
        # or if you intentionally want the controller to accelerate.
        if velocity_mps > 0.0:
            target_speed = min(target_speed, velocity_mps)

        # =============================================
        # ROS YAW RATE
        # =============================================

        # Positive curvature = right turn.
        # Positive ROS angular.z = left turn.
        yaw_rate_target = (
            -target_speed * corrected_curvature
        )

        # Limit yaw rate and yaw acceleration.
        yaw_rate = self.limit_yaw_rate(
            yaw_rate_target,
            dt
        )

        # =============================================
        # OUTPUT
        # =============================================

        return {
            # ROS Twist commands
            "linear_x": target_speed,
            "angular_z": yaw_rate,

            # Curvature components
            "curvature": curvature,
            "curvature_correction": lateral_correction,
            "orientation_correction": orientation_correction,
            "corrected_curvature": corrected_curvature,

            # Lateral debug
            "lateral_error_m": lateral_error,

            # Orientation debug
            "orientation_error_rad": orientation_error,
            "orientation_error_deg": math.degrees(orientation_error),
            "target_heading_rad": target_heading,
            "target_heading_deg": math.degrees(target_heading),

            # Yaw debug
            "yaw_rate_target": yaw_rate_target,
            "yaw_rate_command": yaw_rate,

            # Lookahead distances
            "lookahead_curvature_m": s_curve - vehicle_s,
            "lookahead_lateral_m": s_lateral - vehicle_s,
            "lookahead_orientation_m": s_orientation - vehicle_s
        }

    # ---------------------------------------------
    # Reset controller state
    # ---------------------------------------------

    def reset(self):

        self.integral = 0.0
        self.previous_error = None

        self.orientation_integral = 0.0
        self.previous_orientation_error = None

        self.previous_yaw_rate = 0.0
