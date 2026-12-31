"""
Render in this Blender without freezing it.

Blender's own render job draws each view in a thread of this process. Between the views, a timer
runs the generators of Renderer step by step. All input is ignored meanwhile, except Esc.
"""

import time
import traceback

import bpy
from bpy.app.handlers import persistent
from bpy.types import Operator

from . import common
from .renderer import RENDER, Renderer

LOCKED = "eeVR is rendering, the interface is locked    Esc: Cancel"


class InteractiveJob(common.Job):

    def start(self, context, renderer, frames, done, total):
        """ frames : frame numbers to render, or [None] for a still of the current frame """
        self.status = 'RUNNING'
        self.data = {'done': done, 'total': total, 'view': 0, 'views': len(renderer.directions)}
        self.done = done
        self.renderer = renderer
        self.window = context.window
        self.scene = context.scene
        self.cancelled = False
        self.rendering = False
        self.waiting = None
        self.viewports = None
        self.drawn = 0.0
        self.frame_origin = self.scene.frame_current
        self.lock_origin = self.scene.render.use_lock_interface
        self.display_origin = context.preferences.view.render_display_type
        # Blender's own lock would also block our operator that waits for Esc
        self.scene.render.use_lock_interface = False
        context.preferences.view.render_display_type = 'NONE'
        # events let the finished modal operators of the render job go, even if the mouse never moves
        self.timer = context.window_manager.event_timer_add(0.25, window=self.window)
        self.scene.eeVR.cancel = False
        renderer.on_view = self.count_view
        self.steps = self.all_steps(frames)
        bpy.app.handlers.render_cancel.append(on_render_cancel)
        bpy.app.timers.register(tick, first_interval=0.1)
        common.keep_awake(True)

    def count_view(self):
        self.data['view'] += 1

    def all_steps(self, frames):
        recent = []
        for frame in frames:
            started = time.time()
            if frame is not None and self.scene.frame_current != frame:
                self.scene.frame_set(frame)
            self.data.update(frame=self.scene.frame_current, view=0)
            yield
            yield from self.renderer.render_frame()
            recent = (recent + [time.time() - started])[-20:]
            self.data['seconds'] = sum(recent) / len(recent)
        self.data['view'] = 0
        yield from self.renderer.finish_saving()

    def step(self):
        """ One small piece of work, returns the delay until the next one or None at the end """
        if self.viewports is None:
            # not in the operator, which may still use the area
            self.viewports = common.free_viewports(True)
            return 0.1
        if self.rendering:
            if bpy.app.is_job_running('RENDER'):
                return 0.02
            self.rendering = False
        if self.cancelled:
            return self.finish('CANCELLED')
        if self.waiting is not None:
            if not self.waiting.done():
                return 0.02
            self.waiting = None
        try:
            step = next(self.steps)
        except StopIteration:
            return self.finish('DONE')
        if step == RENDER:
            area = self.window.screen.areas[0]
            with bpy.context.temp_override(window=self.window, area=area, region=area.regions[-1]):
                result = bpy.ops.render.render('INVOKE_DEFAULT', write_still=True)
                if 'CANCELLED' in result:
                    raise RuntimeError("Blender could not start the render")
                # the render job has put its own event handler on top
                bpy.ops.eevr.lock_interface('INVOKE_DEFAULT')
            self.rendering = True
            return 0.02
        self.waiting = step
        return 0.0

    def finish(self, status, error=''):
        self.status = status
        self.data['error'] = error
        on_render_cancel_remove()
        common.keep_awake(False)
        try:
            self.steps.close()  # restores what the current step changed
            self.renderer.clean_up(bpy.context)
        finally:
            self.data['done'] = self.done + self.renderer.saved
            self.renderer = self.steps = self.waiting = None
            bpy.context.window_manager.event_timer_remove(self.timer)
            self.scene.eeVR.cancel = True
            self.scene.render.use_lock_interface = self.lock_origin
            bpy.context.preferences.view.render_display_type = self.display_origin
            if self.scene.frame_current != self.frame_origin:
                self.scene.frame_set(self.frame_origin)
            if self.viewports:
                common.restore_viewports(self.viewports, True)
            common.redraw()
        return None


job = InteractiveJob()


@persistent
def on_render_cancel(*_args):
    job.cancelled = True


def on_render_cancel_remove():
    if on_render_cancel in bpy.app.handlers.render_cancel:
        bpy.app.handlers.render_cancel.remove(on_render_cancel)


def tick():
    if not job.running:
        return None
    try:
        delay = job.step()
    except Exception as e:
        traceback.print_exc()
        return job.finish('ERROR', str(e) or type(e).__name__)
    if job.running and time.time() - job.drawn > 0.5:
        job.drawn = time.time()
        job.data['done'] = job.done + job.renderer.saved
        common.redraw(LOCKED)
    return delay


class LockInterface(Operator):
    """Keeps all input of the window away from Blender while rendering"""

    bl_idname = 'eevr.lock_interface'
    bl_label = "Lock the interface"
    bl_options = {'INTERNAL'}

    latest = 0

    def invoke(self, context, _event):
        LockInterface.latest += 1
        self.number = LockInterface.latest
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, _context, event):
        # only the last one, which is on top, is needed
        if not job.running or self.number != LockInterface.latest:
            return {'FINISHED', 'PASS_THROUGH'}
        if event.type == 'ESC' and event.value == 'PRESS':
            job.cancelled = True
        # timers must reach the rest of Blender
        return {'PASS_THROUGH'} if event.type.startswith('TIMER') else {'RUNNING_MODAL'}


def is_blocked(operator, context):
    if common.has_invalid_condition(operator, context) or common.has_invalid_output(operator, context.scene):
        return True
    if job.running or bpy.app.is_job_running('RENDER'):
        operator.report({'ERROR'}, "eeVR ERROR : Already rendering.")
        return True
    return False


class RenderImage(Operator):
    """Render the current frame"""

    bl_idname = 'eevr.render_image'
    bl_label = "Render a single frame"

    def execute(self, context):
        if is_blocked(self, context):
            return {'CANCELLED'}
        renderer = Renderer(context, False)
        if context.window and not bpy.app.background:
            job.start(context, renderer, [None], 0, 1)
            bpy.ops.eevr.lock_interface('INVOKE_DEFAULT')
            return {'FINISHED'}
        try:
            renderer.run(renderer.render_frame())
            renderer.run(renderer.finish_saving())
        finally:
            renderer.clean_up(context)
        return {'FINISHED'}


class RenderAnimation(Operator):
    """Render out the animation"""

    bl_idname = 'eevr.render_animation'
    bl_label = "Render the animation"

    def execute(self, context):
        if is_blocked(self, context):
            return {'CANCELLED'}
        scene = context.scene
        frames, total = common.frames_to_render(scene)
        message = common.check_existing(scene, frames)
        if message:
            self.report({'ERROR'}, message)
            return {'CANCELLED'}
        if not frames:
            self.report({'INFO'}, "eeVR : All frames already exist.")
            return {'FINISHED'}
        renderer = Renderer(context, True)
        if context.window and not bpy.app.background:
            job.start(context, renderer, frames, total - len(frames), total)
            bpy.ops.eevr.lock_interface('INVOKE_DEFAULT')
            return {'FINISHED'}
        try:
            for frame in frames:
                scene.frame_set(frame)
                renderer.run(renderer.render_frame())
            renderer.run(renderer.finish_saving())
        finally:
            renderer.clean_up(context)
        return {'FINISHED'}


class Cancel(Operator):
    """Cancel the render. Finished frames are kept"""

    bl_idname = 'eevr.render_cancel'
    bl_label = "Cancel the render"

    def execute(self, _context):
        job.cancelled = True
        return {'FINISHED'}


def draw_statusbar(self, _context):
    job.draw_statusbar(self.layout)


classes = (LockInterface, RenderImage, RenderAnimation, Cancel)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    if not bpy.app.background:
        bpy.types.STATUSBAR_HT_header.append(draw_statusbar)


def unregister():
    if job.running:
        job.finish('CANCELLED')
    if not bpy.app.background:
        bpy.types.STATUSBAR_HT_header.remove(draw_statusbar)
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
