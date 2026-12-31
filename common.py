""" Things shared by the interactive and the separate process rendering """

import os
import sys
from math import ceil

import bpy


def has_invalid_condition(operator, context):
    if context.scene.camera is None:
        operator.report({'ERROR'}, "eeVR ERROR : Scene camera is not set.")
        return True
    if context.active_object is not None and context.active_object.mode != 'OBJECT':
        operator.report({'ERROR'}, "eeVR ERROR : Active object's mode is not object mode.")
        return True
    if not bpy.data.filepath:
        operator.report({'ERROR'}, "eeVR ERROR : Save the file before rendering.")
        return True
    return False


# ---- output ----

def has_invalid_output(operator, scene):
    """ The output goes where the Output properties say, like Blender's own renders """
    render = scene.render
    if render.is_movie_format:
        operator.report({'ERROR'}, "eeVR ERROR : Video formats are not supported. Choose an image format in the Output"
                                   " properties.")
        return True
    if not os.path.isabs(os.path.dirname(render.frame_path())):
        operator.report({'ERROR'}, "eeVR ERROR : The path in the Output properties is not valid.")
        return True
    return False


def frames_to_render(scene):
    """ Frames that have to be rendered, and the number of all frames. Follows the Overwrite option """
    frames = range(scene.frame_start, scene.frame_end + 1, scene.frame_step)
    if scene.render.use_overwrite:
        return list(frames), len(frames)

    def exists(frame):
        try:
            return os.path.getsize(scene.render.frame_path(frame=frame)) > 0
        except OSError:
            return False

    return [f for f in frames if not exists(f)], len(frames)


def check_existing(scene, missing):
    """ Refuse to continue frames of another size. Returns an error message or None """
    missing = set(missing)
    existing = next((f for f in range(scene.frame_start, scene.frame_end + 1, scene.frame_step) if f not in missing), None)
    if existing is None:
        return None
    render = scene.render
    width, height = (ceil(v * render.resolution_percentage / 100.0) for v in (render.resolution_x, render.resolution_y))
    sizes = {'SIDEBYSIDE': (width * 2, height), 'TOPBOTTOM': (width, height * 2)}
    if not render.use_multiview:
        allowed = [(width, height)]
    else:
        mode = render.image_settings.stereo_3d_format.display_mode
        # with the other modes, Renderer chooses one of them
        allowed = [sizes[mode]] if mode in sizes else list(sizes.values())
    path = render.frame_path(frame=existing)
    try:
        image = bpy.data.images.load(path)
    except RuntimeError as e:
        return f"eeVR ERROR : {e}"
    found = tuple(image.size)
    bpy.data.images.remove(image)
    if found in allowed:
        return None
    return f"eeVR ERROR : '{path}' has {found[0]} x {found[1]} pixels, but {allowed[0][0]} x {allowed[0][1]} are set."\
        " Restore the settings, change the output path or enable Overwrite."


def keep_awake(enable):
    """ No idle sleep while rendering. Windows only, ends with the process at the latest """
    if sys.platform == 'win32':
        import ctypes
        # ES_CONTINUOUS, ES_SYSTEM_REQUIRED
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if enable else 0x80000000)


# ---- viewports ----

def free_viewports(hide):
    """ Viewports hold video memory. Rendered ones can make a render several times slower """
    changed = []
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                shading = area.spaces.active.shading
                if hide or shading.type in {'RENDERED', 'MATERIAL'}:
                    changed.append((area.as_pointer(), shading.type))
                    shading.type = 'SOLID'
                    if hide:
                        # the 3D view and its settings stay stored in the area
                        area.type = 'INFO'
    return changed


def restore_viewports(changed, hidden):
    types = dict(changed)
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.as_pointer() not in types:
                continue
            if hidden and area.type == 'INFO':
                area.type = 'VIEW_3D'
            if area.type == 'VIEW_3D':
                shading = area.spaces.active.shading
                if shading.type == 'SOLID':
                    shading.type = types[area.as_pointer()]


# ---- progress ----

def redraw(status=None):
    """ Refresh the panel and the status bar """
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'PROPERTIES':
                area.tag_redraw()
        window.workspace.status_text_set(status)


def duration(seconds):
    minutes = int(seconds // 60)
    days, hours, minutes = minutes // 1440, minutes // 60 % 24, minutes % 60
    if days:
        return f"{days}d {hours}h"
    return f"{hours}h {minutes:02d}m" if hours else f"{minutes}m" if minutes else "<1m"


class Job:
    """ State of a render, as shown in the panel and the status bar """

    def __init__(self):
        self.status = ''
        # done, total, frame, view, views, seconds (per frame), error
        self.data = {}

    @property
    def running(self):
        return self.status == 'RUNNING'

    def summary(self):
        """ factor, bar text, detail text """
        data = self.data
        total = data.get('total', 0)
        if not total:
            return 0.0, "Starting...", "Loading the file"
        done = data['done']
        part = data.get('view', 0) / max(1, data.get('views', 1))
        factor = min(1.0, (done + part) / total)
        detail = f"Frame {data.get('frame', '-')}  view {data.get('view', 0)}/{data.get('views', 0)}"
        seconds = data.get('seconds')
        if seconds:
            detail += f"  |  {seconds:.0f} s/frame  |  {duration(max(0, total - done - part) * seconds)} left"
        return factor, f"{done} / {total}  ({factor * 100:.1f}%)", detail

    @staticmethod
    def draw_bar(layout, factor, text):
        if bpy.app.version >= (4, 0, 0):
            layout.progress(factor=factor, type='BAR', text=text)
        else:
            layout.label(text=text)

    def draw(self, layout):
        if self.running:
            factor, text, detail = self.summary()
            self.draw_bar(layout, factor, text)
            layout.label(text=detail)
        elif self.status == 'DONE':
            layout.label(icon='CHECKMARK', text="Finished")
        elif self.status == 'CANCELLED':
            layout.label(icon='INFO', text="Cancelled")
        elif self.status == 'ERROR':
            layout.label(icon='ERROR', text=f"Failed: {self.data.get('error', '')}")
        elif self.status == 'STOPPED':
            layout.label(icon='ERROR', text="Render process stopped unexpectedly")

    def draw_statusbar(self, layout):
        if self.running:
            factor, text, _detail = self.summary()
            row = layout.row()
            row.ui_units_x = 14
            self.draw_bar(row, factor, f"eeVR  {text}")
