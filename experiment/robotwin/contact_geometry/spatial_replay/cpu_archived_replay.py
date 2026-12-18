"""Process-local, renderer-free SAPIEN setup for archived clean lift_pot trajectories."""
import importlib
from types import SimpleNamespace


def disable_gpu_before_task_import():
    import os
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES='' for the CPU-only replay")
    os.environ["SIDAZHU_PHYSICS_ONLY"] = "1"


def install():
    import sapien.core as sapien
    from sapien.wrapper.actor_builder import ActorBuilder
    from sapien.wrapper import urdf_loader
    from envs.robot.planner import MplibPlanner
    from envs.robot.robot import Robot

    def ignore(*args, **kwargs):
        pass

    class PhysicsScene(sapien.Scene):
        ambient_light = [0.0, 0.0, 0.0]

        def set_ambient_light(self, value):
            self.ambient_light = value

        def add_directional_light(self, *args, **kwargs):
            return SimpleNamespace(set_color=ignore)

        add_point_light = add_directional_light
        def add_ground(self, altitude, **kwargs):
            return super().add_ground(altitude, render=False, **kwargs)

        def add_camera(self, **kwargs):
            # Reuse RoboTwin's camera setup, including its RNG calls.
            return SimpleNamespace(entity=sapien.Entity())

        def update_render(self):
            pass


    def create_scene(engine, config):
        sapien.physx.set_scene_config(config)
        return PhysicsScene([sapien.physx.PhysxCpuSystem()])

    sapien.Engine.create_scene = create_scene
    sapien.SapienRenderer = ignore
    sapien.render.set_camera_shader_dir = ignore
    sapien.render.set_ray_tracing_samples_per_pixel = ignore
    sapien.render.set_ray_tracing_path_depth = ignore
    sapien.render.set_ray_tracing_denoiser = ignore

    for name in ("add_plane_visual", "add_box_visual", "add_sphere_visual", "add_capsule_visual",
                 "add_cylinder_visual", "add_visual_from_file"):
        setattr(ActorBuilder, name, ignore)
    urdf_loader.RenderMaterial = lambda *a, **k: SimpleNamespace()
    urdf_loader.RenderTexture2D = ignore
    def use_archived_plans(robot, scene=None):
        robot.communication_flag = False
        class GripperPlanner:
            plan_grippers = MplibPlanner.plan_grippers
        robot.left_planner = GripperPlanner()
        robot.right_planner = GripperPlanner()

    Robot.set_planner = use_archived_plans

    module = importlib.import_module("envs.utils.create_actor")

    def create_entity_box(scene, pose, half_size, color=None, is_static=False, name="", texture_id=None):
        scene, pose = module.preprocess(scene, pose)
        entity = sapien.Entity()
        entity.set_name(name)
        entity.set_pose(pose)
        rigid = (sapien.physx.PhysxRigidStaticComponent() if is_static
                 else sapien.physx.PhysxRigidDynamicComponent())
        rigid.attach(sapien.physx.PhysxCollisionShapeBox(
            half_size=half_size, material=scene.default_physical_material))
        entity.add_component(rigid)
        entity.set_pose(pose)
        scene.add_entity(entity)
        return entity

    module.create_entity_box = create_entity_box

    base_task = importlib.import_module("envs._base_task")
    create_table = base_task.create_table

    def create_physics_table(*args, **kwargs):
        kwargs["texture_id"] = None
        return create_table(*args, **kwargs)

    base_task.create_table = create_physics_table
