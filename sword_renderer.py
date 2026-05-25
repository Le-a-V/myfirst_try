import numpy as np
import moderngl
import glfw
from pyrr import Matrix44, Vector3


# ─── Shaders ────────────────────────────────────────────────

VERTEX_SHADER = """
    #version 330 core

    layout(location = 0) in vec3 in_position;
    layout(location = 1) in vec3 in_normal;
    layout(location = 2) in vec3 in_color;

    uniform mat4 u_view;
    uniform mat4 u_projection;
    uniform mat4 u_model[60];

    out vec3 v_normal;
    out vec3 v_color;
    out vec3 v_world_pos;

    void main() {
        mat4 model = u_model[gl_InstanceID];
        vec4 world_pos = model * vec4(in_position, 1.0);
        v_world_pos = world_pos.xyz;
        v_normal = mat3(model) * in_normal;
        v_color = in_color;
        gl_Position = u_projection * u_view * world_pos;
    }
"""

FRAGMENT_SHADER = """
    #version 330 core

    in vec3 v_normal;
    in vec3 v_color;
    in vec3 v_world_pos;

    uniform vec3 u_light_pos;
    uniform vec3 u_camera_pos;
    uniform vec3 u_ambient;
    uniform float u_time;

    out vec4 frag_color;

    void main() {
        vec3 N = normalize(v_normal);
        vec3 L = normalize(u_light_pos - v_world_pos);
        vec3 V = normalize(u_camera_pos - v_world_pos);
        vec3 H = normalize(L + V);

        float diff = max(dot(N, L), 0.0);
        float spec = pow(max(dot(N, H), 0.0), 64.0);

        vec3 ambient = u_ambient * v_color;
        vec3 diffuse = diff * v_color * 0.8;
        vec3 specular = spec * vec3(1.0, 0.95, 0.7) * 0.6;

        float fresnel = pow(1.0 - abs(dot(N, V)), 3.0);
        float pulse = 0.7 + 0.3 * sin(u_time * 2.0 + v_world_pos.y);
        vec3 rim = fresnel * vec3(0.3, 0.5, 0.9) * 0.3 * pulse;

        frag_color = vec4(ambient + diffuse + specular + rim, 1.0);
    }
"""

PARTICLE_VERTEX = """
    #version 330 core

    layout(location = 0) in vec3 in_position;
    layout(location = 1) in float in_size;
    layout(location = 2) in float in_alpha;

    uniform mat4 u_view;
    uniform mat4 u_projection;

    out float v_alpha;

    void main() {
        vec4 world_pos = vec4(in_position, 1.0);
        gl_Position = u_projection * u_view * world_pos;
        gl_PointSize = in_size;
        v_alpha = in_alpha;
    }
"""

PARTICLE_FRAGMENT = """
    #version 330 core

    in float v_alpha;
    out vec4 frag_color;

    void main() {
        float d = length(gl_PointCoord - 0.5) * 2.0;
        float alpha = v_alpha * (1.0 - smoothstep(0.0, 1.0, d));
        frag_color = vec4(0.6, 0.8, 1.0, alpha);
    }
"""


# ─── Sword mesh generator ──────────────────────────────────

def create_sword_mesh(scale=0.2):
    """Generate a simple sword as a collection of box primitives."""
    all_verts = []
    all_norms = []
    all_colors = []

    def add_box(cx, cy, cz, sx, sy, sz, color):
        cx *= scale; cy *= scale; cz *= scale
        sx *= scale; sy *= scale; sz *= scale
        x0, x1 = cx - sx / 2, cx + sx / 2
        y0, y1 = cy - sy / 2, cy + sy / 2
        z0, z1 = cz - sz / 2, cz + sz / 2

        faces = [
            ([x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0], [0, 0, -1]),
            ([x0, y0, z1, x0, y1, z1, x1, y1, z1, x1, y0, z1], [0, 0, 1]),
            ([x0, y0, z0, x0, y1, z0, x0, y1, z1, x0, y0, z1], [-1, 0, 0]),
            ([x1, y0, z1, x1, y1, z1, x1, y1, z0, x1, y0, z0], [1, 0, 0]),
            ([x0, y0, z1, x0, y0, z0, x1, y0, z0, x1, y0, z1], [0, -1, 0]),
            ([x0, y1, z0, x0, y1, z1, x1, y1, z1, x1, y1, z0], [0, 1, 0]),
        ]

        for verts_flat, normal in faces:
            for i in range(2):
                a, b, c = 0, 1 + i, 2 + i
                for idx in [a, b, c]:
                    all_verts.append(verts_flat[idx * 3 : idx * 3 + 3])
                    all_norms.append(normal)
                    all_colors.append(color)

    add_box(0, 1.8, 0, 0.06, 3.2, 0.02, [0.85, 0.88, 0.95])
    add_box(0, 3.35, 0, 0.03, 0.25, 0.01, [0.9, 0.92, 0.98])
    add_box(0, 0.15, 0, 0.35, 0.06, 0.06, [0.85, 0.7, 0.2])
    add_box(0, -0.65, 0, 0.05, 1.5, 0.04, [0.25, 0.2, 0.15])
    add_box(0, -1.42, 0, 0.08, 0.12, 0.06, [0.7, 0.6, 0.3])

    verts = np.array(all_verts, dtype=np.float32)
    norms = np.array(all_norms, dtype=np.float32)
    colors = np.array(all_colors, dtype=np.float32)

    return verts, norms, colors


# ─── Renderer ───────────────────────────────────────────────

class SwordRenderer:
    def __init__(self, width=1280, height=720):
        self.width = width
        self.height = height
        self.window = None
        self.ctx = None

        self.sword_prog = None
        self.particle_prog = None
        self.sword_vao = None
        self.sword_vertex_count = 0
        self.instance_vbo = None
        self.sword_vbo = None
        self.particle_vao = None
        self.particle_count = 100

        self.view = Matrix44.identity()
        self.projection = Matrix44.identity()

        self.camera_angle_h = 0.5
        self.camera_angle_v = 0.4
        self.camera_distance = 10.0
        self.camera_target = np.array([0.0, 0.0, 0.0], dtype=np.float32)

        self.current_models = None
        self.running = False
        self.camera_pos = np.array([0.0, 5.0, 10.0], dtype=np.float32)

    def init_gl(self):
        if not glfw.init():
            raise RuntimeError("GLFW init failed")

        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, 1)
        glfw.window_hint(glfw.SAMPLES, 4)

        self.window = glfw.create_window(
            self.width, self.height, "Sword Array", None, None
        )
        if not self.window:
            glfw.terminate()
            raise RuntimeError("GLFW window creation failed")

        glfw.make_context_current(self.window)
        glfw.swap_interval(1)

        glfw.set_scroll_callback(self.window, self._scroll_callback)
        glfw.set_key_callback(self.window, self._key_callback)
        glfw.set_framebuffer_size_callback(self.window, self._resize_callback)

        self.ctx = moderngl.create_context()
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

        self._setup_sword()
        self._setup_particles()
        self._update_projection()

    def _setup_sword(self):
        self.sword_prog = self.ctx.program(
            vertex_shader=VERTEX_SHADER, fragment_shader=FRAGMENT_SHADER
        )

        verts, norms, colors = create_sword_mesh()
        self.sword_vertex_count = len(verts)

        self.sword_vbo = self.ctx.buffer(
            np.hstack([verts, norms, colors]).tobytes()
        )

        self.sword_vao = self.ctx.vertex_array(
            self.sword_prog,
            [(self.sword_vbo, "3f 3f 3f", "in_position", "in_normal", "in_color")],
        )

    def _setup_particles(self):
        self.particle_prog = self.ctx.program(
            vertex_shader=PARTICLE_VERTEX, fragment_shader=PARTICLE_FRAGMENT
        )

        positions = np.random.uniform(-3, 3, (self.particle_count, 3)).astype(np.float32)
        sizes = np.random.uniform(1.0, 4.0, self.particle_count).astype(np.float32)
        alphas = np.random.uniform(0.1, 0.5, self.particle_count).astype(np.float32)

        vbo = self.ctx.buffer(
            np.hstack([positions, sizes.reshape(-1, 1), alphas.reshape(-1, 1)]).tobytes()
        )

        self.particle_vao = self.ctx.vertex_array(
            self.particle_prog,
            [(vbo, "3f 1f 1f", "in_position", "in_size", "in_alpha")],
        )

    def _update_projection(self):
        aspect = self.width / self.height
        self.projection = Matrix44.perspective_projection(45.0, aspect, 0.1, 100.0)

    def _scroll_callback(self, window, xoffset, yoffset):
        self.camera_distance -= yoffset * 0.5
        self.camera_distance = max(2.0, min(20.0, self.camera_distance))

    def _key_callback(self, window, key, scancode, action, mods):
        if key == glfw.KEY_ESCAPE and action == glfw.PRESS:
            self.running = False

    def _resize_callback(self, window, width, height):
        self.width = width
        self.height = height
        self.ctx.viewport = (0, 0, width, height)
        self._update_projection()

    def update_camera(self, dt, target_pos=None):
        if target_pos is not None:
            # Smooth camera target toward hand position
            self.camera_target = self.camera_target + (target_pos - self.camera_target) * min(dt * 3.0, 1.0)

        self.camera_angle_h += dt * 0.3
        self.camera_angle_v = np.clip(self.camera_angle_v, 0.1, np.pi / 2 - 0.1)

        cam_x = self.camera_target[0] + self.camera_distance * np.cos(self.camera_angle_v) * np.sin(self.camera_angle_h)
        cam_y = self.camera_target[1] + self.camera_distance * np.sin(self.camera_angle_v)
        cam_z = self.camera_target[2] + self.camera_distance * np.cos(self.camera_angle_v) * np.cos(self.camera_angle_h)

        eye = Vector3([cam_x, cam_y, cam_z])
        target = Vector3(self.camera_target)
        up = Vector3([0.0, 1.0, 0.0])
        self.view = Matrix44.look_at(eye, target, up)
        self.camera_pos = np.array([cam_x, cam_y, cam_z], dtype=np.float32)

    def set_sword_models(self, models):
        """models: list of 4x4 numpy matrices (one per sword)."""
        self.current_models = models

    def render(self, time):
        if glfw.window_should_close(self.window):
            self.running = False
            return

        glfw.poll_events()
        self.ctx.clear(0.04, 0.02, 0.08, 1.0)

        # ── Render particles (background glow) ──
        self.particle_prog["u_view"].write(self.view.astype(np.float32).tobytes())
        self.particle_prog["u_projection"].write(self.projection.astype(np.float32).tobytes())
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.particle_vao.render(moderngl.POINTS)
        self.ctx.enable(moderngl.DEPTH_TEST)

        # ── Render swords ──
        if self.current_models is not None and len(self.current_models) > 0:
            self.sword_prog["u_view"].write(self.view.astype(np.float32).tobytes())
            self.sword_prog["u_projection"].write(self.projection.astype(np.float32).tobytes())
            self.sword_prog["u_light_pos"].write(np.array([5.0, 8.0, 5.0], dtype=np.float32).tobytes())
            self.sword_prog["u_camera_pos"].write(self.camera_pos.tobytes())
            self.sword_prog["u_ambient"].write(np.array([0.15, 0.12, 0.2], dtype=np.float32).tobytes())
            self.sword_prog["u_time"].write(np.array([time], dtype=np.float32).tobytes())

            # Write all model matrices as a uniform array
            all_mats = np.zeros((60, 16), dtype=np.float32)
            for i, mat in enumerate(self.current_models):
                if i >= 60:
                    break
                all_mats[i] = np.array(mat, dtype=np.float32).flatten()
            self.sword_prog["u_model"].write(all_mats.tobytes())

            self.sword_vao.render(instances=len(self.current_models))

        glfw.swap_buffers(self.window)

    def should_close(self):
        return glfw.window_should_close(self.window) or not self.running

    def destroy(self):
        if self.window:
            glfw.destroy_window(self.window)
            glfw.terminate()
