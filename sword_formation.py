import numpy as np
from pyrr import Matrix44, Vector3, Quaternion


NUM_SWORDS = 60
TRANSITION_SPEED = 4.0  # how fast swords lerp to target (units/sec)


def fibonacci_sphere(n):
    """Return n points evenly distributed on a unit sphere."""
    points = np.zeros((n, 3))
    phi = np.pi * (3.0 - np.sqrt(5.0))
    for i in range(n):
        y = 1.0 - (i / float(n - 1)) * 2.0
        radius = np.sqrt(1.0 - y * y)
        theta = phi * i
        points[i] = [np.cos(theta) * radius, y, np.sin(theta) * radius]
    return points


def normalize(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-8 else v


def rotation_matrix_from_to(src, dst):
    """Rotation matrix that rotates src direction to dst direction."""
    src = normalize(src)
    dst = normalize(dst)
    v = np.cross(src, dst)
    c = np.dot(src, dst)

    if c > 0.9999:
        return Matrix44.identity()
    if c < -0.9999:
        # 180 degree rotation around any perpendicular axis
        perp = np.array([1.0, 0.0, 0.0]) if abs(src[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        v = np.cross(src, perp)
        v = normalize(v)
        q = Quaternion([v[0], v[1], v[2], 0.0])
    else:
        s = np.sqrt((1.0 + c) * 2.0)
        inv = 1.0 / s
        q = Quaternion([v[0] * inv, v[1] * inv, v[2] * inv, s * 0.5])

    q = Quaternion(normalize([q.x, q.y, q.z, q.w]))
    return q.matrix44


def sword_model_matrix(position, forward_dir, up_dir=np.array([0.0, 1.0, 0.0])):
    """
    Create a 4x4 model matrix for a sword.
    Sword model's default forward is +Y (tip up), so we align model's +Y to forward_dir.
    """
    forward = normalize(forward_dir)
    up = normalize(up_dir)

    # Orthogonalize up against forward
    right = normalize(np.cross(up, forward))
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
        up = normalize(np.cross(forward, right))
    else:
        up = normalize(np.cross(forward, right))

    # Model +Y = forward, Model +Z = right, Model +X = up
    mat = np.eye(4, dtype=np.float32)
    mat[0, :3] = up         # model X -> world
    mat[1, :3] = forward     # model Y -> world (sword tip direction)
    mat[2, :3] = right       # model Z -> world
    mat[3, :3] = position    # translation
    mat[3, 3] = 1.0
    return mat


class SwordFormation:
    def __init__(self, num_swords=NUM_SWORDS):
        self.num_swords = num_swords
        # Current actual positions/rotations (lerped toward target)
        self.positions = np.zeros((num_swords, 3), dtype=np.float32)
        self.forwards = np.zeros((num_swords, 3), dtype=np.float32)
        # Initialize to default orientation
        self.forwards[:, 1] = 1.0

        # Accumulated phase for spiral animation
        self.spiral_phase = 0.0
        self.sphere_angle = 0.0

    def _map_hand_to_3d(self, hand_center, depth):
        """Map normalized (0-1) hand coords to 3D world space."""
        x = (hand_center[0] - 0.5) * 8.0
        y = (0.5 - hand_center[1]) * 5.0
        z = (depth - 3.0) * 2.0
        return np.array([x, y, z], dtype=np.float32)

    def compute_target_formation(self, hand_info, dt):
        """
        Compute target positions and directions for all swords based on hand info.
        Returns list of 4x4 model matrices.
        """
        if not hand_info or not hand_info["hand_detected"]:
            # No hand: slowly rotate in place
            self.sphere_angle += dt * 0.5
            return self._make_idle_models()

        finger_count = hand_info["finger_count"]
        center_3d = self._map_hand_to_3d(
            hand_info["smoothed_center"], hand_info["smoothed_depth"]
        )
        depth_factor = max(0.3, hand_info["smoothed_depth"] / 3.0)

        if finger_count == 0:
            targets = self._sphere_formation(center_3d, depth_factor, dt)
        elif finger_count == 2:
            targets = self._spiral_formation(hand_info, center_3d, depth_factor, dt)
        elif finger_count == 1:
            targets = self._line_formation(hand_info, center_3d, depth_factor)
        else:  # 3, 4, 5 fingers → default circle
            targets = self._circle_formation(center_3d, depth_factor, dt)

        # Smooth lerp toward targets
        self._smooth_transition(targets, dt)
        return [sword_model_matrix(self.positions[i], self.forwards[i])
                for i in range(self.num_swords)]

    def _sphere_formation(self, center, radius_factor, dt):
        """Swords on a Fibonacci sphere surface."""
        self.sphere_angle += dt * 0.8
        radius = 2.0 * radius_factor

        sphere_points = fibonacci_sphere(self.num_swords)

        # Rotate sphere
        angle = self.sphere_angle
        rot_mat = np.array([
            [np.cos(angle), 0, np.sin(angle)],
            [0, 1, 0],
            [-np.sin(angle), 0, np.cos(angle)],
        ])

        targets = []
        for pt in sphere_points:
            world_pos = rot_mat @ (pt * radius) + center
            outward = normalize(world_pos - center)
            targets.append((world_pos, outward))
        return targets

    def _spiral_formation(self, hand_info, center_3d, radius_factor, dt):
        """Double-layer helix along fingertip direction. Inner layer spins faster."""
        ftip_dir = hand_info["fingertip_dir"]
        ftip_mid = hand_info["fingertip_mid"]
        velocity = hand_info["fingertip_velocity"]

        spiral_center = self._map_hand_to_3d(ftip_mid, hand_info["smoothed_depth"])

        axis = np.array([ftip_dir[0], -ftip_dir[1], 0.0], dtype=np.float32)
        axis = normalize(axis)

        speed = np.linalg.norm(velocity) * 15.0
        base_speed = max(speed, 0.3) * dt * 3.0
        self.spiral_phase += base_speed

        perp1 = np.array([-axis[1], axis[0], axis[2]], dtype=np.float32)
        if np.linalg.norm(perp1) < 0.1:
            perp1 = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        perp1 = normalize(perp1)
        perp2 = normalize(np.cross(axis, perp1))

        height_range = 2.5 * radius_factor
        turns = 4.0

        half = self.num_swords // 2
        targets = [None] * self.num_swords

        # Inner layer: smaller radius, faster rotation
        inner_radius = 0.6 * radius_factor
        inner_speed = self.spiral_phase * 2.0  # fast
        for i in range(half):
            t = i / float(half)
            angle = inner_speed + t * turns * 2.0 * np.pi
            h = (t - 0.5) * height_range
            radial = perp1 * np.cos(angle) + perp2 * np.sin(angle)
            pos = spiral_center + axis * h + radial * inner_radius
            tangent = -perp1 * np.sin(angle) + perp2 * np.cos(angle)
            tangent = normalize(tangent * 0.3 + axis * 0.7)
            targets[i] = (pos, tangent)

        # Outer layer: larger radius, slower rotation
        outer_radius = 1.2 * radius_factor
        outer_speed = self.spiral_phase * 0.6  # slow
        for i in range(half, self.num_swords):
            t = (i - half) / float(self.num_swords - half)
            angle = outer_speed + t * turns * 2.0 * np.pi
            h = (t - 0.5) * height_range
            radial = perp1 * np.cos(angle) + perp2 * np.sin(angle)
            pos = spiral_center + axis * h + radial * outer_radius
            tangent = -perp1 * np.sin(angle) + perp2 * np.cos(angle)
            tangent = normalize(tangent * 0.3 + axis * 0.7)
            targets[i] = (pos, tangent)

        return targets

    def _line_formation(self, hand_info, center_3d, radius_factor):
        """Swords in a line pointing along finger direction."""
        ftip_dir = hand_info.get("fingertip_dir", np.array([0.0, -1.0]))
        axis = np.array([ftip_dir[0], -ftip_dir[1], 0.0], dtype=np.float32)
        axis = normalize(axis)
        spacing = 0.6 * radius_factor

        targets = []
        for i in range(self.num_swords):
            offset = (i - self.num_swords / 2.0 + 0.5) * spacing
            pos = center_3d + axis * offset
            targets.append((pos, axis))
        return targets

    def _triangle_formation(self, center_3d, radius_factor, dt):
        """Triangle formation that slowly rotates."""
        self.sphere_angle += dt * 1.0
        size = 1.8 * radius_factor
        angle = self.sphere_angle

        tri_vertices = [
            np.array([0.0, size, 0.0]),
            np.array([-size * np.sqrt(3) / 2, -size / 2, 0.0]),
            np.array([size * np.sqrt(3) / 2, -size / 2, 0.0]),
        ]

        rot_mat = np.array([
            [np.cos(angle), -np.sin(angle), 0],
            [np.sin(angle), np.cos(angle), 0],
            [0, 0, 1],
        ])

        targets = []
        for i in range(self.num_swords):
            if i < 3:
                pos = rot_mat @ tri_vertices[i] + center_3d
            else:
                dist = 0.6 * (i - 2) * radius_factor
                pos = rot_mat @ np.array([0.0, -dist, dist * 0.3]) + center_3d
            outward = normalize(pos - center_3d)
            targets.append((pos, outward))
        return targets

    def _square_formation(self, center_3d, radius_factor):
        """Square formation."""
        size = 1.5 * radius_factor
        targets = []
        for i in range(self.num_swords):
            quadrant = i / float(self.num_swords)
            angle = quadrant * 2.0 * np.pi
            pos = center_3d + np.array([
                np.cos(angle) * size,
                np.sin(angle) * size,
                0.0
            ], dtype=np.float32)
            outward = normalize(pos - center_3d)
            targets.append((pos, outward))
        return targets

    def _circle_formation(self, center_3d, radius_factor, dt):
        """Large circle formation."""
        self.sphere_angle += dt * 0.6
        radius = 2.5 * radius_factor
        angle_base = self.sphere_angle

        targets = []
        for i in range(self.num_swords):
            angle = angle_base + i * 2.0 * np.pi / self.num_swords
            pos = center_3d + np.array([
                np.cos(angle) * radius,
                np.sin(i * 0.5) * 0.5 * radius_factor,
                np.sin(angle) * radius
            ], dtype=np.float32)
            outward = normalize(pos - center_3d)
            targets.append((pos, outward))
        return targets

    def _make_idle_models(self):
        """Keep swords at current positions with slow drift."""
        return [sword_model_matrix(self.positions[i], self.forwards[i])
                for i in range(self.num_swords)]

    def _smooth_transition(self, targets, dt):
        """Lerp current positions toward target positions."""
        t = min(TRANSITION_SPEED * dt, 1.0)
        for i, (target_pos, target_dir) in enumerate(targets):
            self.positions[i] = self.positions[i] + (target_pos - self.positions[i]) * t
            current_dir = normalize(self.forwards[i])
            target_dir = normalize(target_dir)

            # Slerp for direction
            dot = np.clip(np.dot(current_dir, target_dir), -1.0, 1.0)
            if dot > 0.9999:
                self.forwards[i] = target_dir
            else:
                angle = np.arccos(dot)
                blend = t
                sin_angle = np.sin(angle)
                if sin_angle > 1e-6:
                    a = np.sin((1 - blend) * angle) / sin_angle
                    b = np.sin(blend * angle) / sin_angle
                    self.forwards[i] = a * current_dir + b * target_dir
                    self.forwards[i] = normalize(self.forwards[i])
                else:
                    self.forwards[i] = target_dir
