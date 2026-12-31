""" Render the animation in a separate Blender process, so that this one stays usable """

import base64
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time

import bpy
from bpy.app.handlers import persistent
from bpy.types import Operator

from . import common


def progress_path():
    """ Where the render process of the current file reports its progress. Another Blender must find it, too """
    name = os.path.normcase(os.path.abspath(bpy.data.filepath))
    return os.path.join(tempfile.gettempdir(), f"eevr_{hashlib.sha1(name.encode()).hexdigest()[:16]}.json")


def is_alive(pid, proc=None):
    """ Is this process still a running Blender? """
    if proc is not None:
        return proc.poll() is None
    if not pid:
        return False
    if sys.platform == 'win32':
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL('kernel32', use_last_error=True)
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        k32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
        k32.QueryFullProcessImageNameW.argtypes = (wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
                                                   ctypes.POINTER(wintypes.DWORD))
        k32.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = wintypes.DWORD()
            if not k32.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value != 259:  # STILL_ACTIVE
                return False
            size = wintypes.DWORD(1024)
            name = ctypes.create_unicode_buffer(1024)
            # the id may have been reused by an unrelated program
            return bool(k32.QueryFullProcessImageNameW(handle, 0, name, ctypes.byref(size))) \
                and 'blender' in os.path.basename(name.value).lower()
        finally:
            k32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def read_progress(path):
    try:
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


class BackgroundJob(common.Job):

    def start(self, path, pid, proc, data):
        self.status = 'RUNNING'
        self.path = path
        self.pid = pid
        self.proc = proc
        self.data = data
        self.viewports = None
        if not bpy.app.timers.is_registered(tick):
            bpy.app.timers.register(tick, first_interval=0.5, persistent=True)

    @property
    def alive(self):
        return is_alive(self.pid, self.proc)

    def update(self):
        if self.viewports is None:
            # not in the operator, which may still use the area
            self.viewports = common.free_viewports(False)
        # check the process first: its last progress is then certainly on disk
        alive = self.alive
        data = read_progress(self.path)
        if data and data.get('pid') == self.pid:
            self.data = data
        if not alive:
            self.finish({'done': 'DONE', 'error': 'ERROR'}.get(self.data.get('state'), 'STOPPED'))

    def finish(self, status):
        self.status = status
        if self.viewports:
            common.restore_viewports(self.viewports, False)
        try:
            os.remove(self.path)
        except OSError:
            pass  # not written yet


job = BackgroundJob()


def tick():
    if not job.running:
        return None
    job.update()
    common.redraw()
    return 1.0 if job.running else None


def attach():
    """ Pick up a render of this file that is still running, e.g. after Blender was restarted """
    if not job.running and bpy.data.filepath:
        path = progress_path()
        data = read_progress(path)
        if data and data.get('state') == 'running' and is_alive(data.get('pid')):
            job.start(path, data['pid'], None, data)
        else:
            job.status = ''


@persistent
def on_load(_file):
    attach()


class RenderBackground(Operator):
    """Render the animation in a separate process. You can keep working in this window"""

    bl_idname = 'eevr.render_background'
    bl_label = "Render the animation in a separate process"

    def execute(self, context):
        if common.has_invalid_condition(self, context) or common.has_invalid_output(self, context.scene):
            return {'CANCELLED'}
        if job.running:
            self.report({'ERROR'}, "eeVR ERROR : Already rendering.")
            return {'CANCELLED'}
        # the other process reads the file from the disk
        if bpy.data.is_dirty:
            self.report({'ERROR'}, "eeVR ERROR : Save the file before rendering in a separate process.")
            return {'CANCELLED'}

        scene = context.scene
        attach()
        if job.running:
            self.report({'ERROR'}, "eeVR ERROR : This file is already being rendered.")
            return {'CANCELLED'}
        frames, _total = common.frames_to_render(scene)
        message = common.check_existing(scene, frames)
        if message:
            self.report({'ERROR'}, message)
            return {'CANCELLED'}
        if not frames:
            self.report({'INFO'}, "eeVR : All frames already exist.")
            return {'FINISHED'}

        path = progress_path()
        args = {'package': __package__, 'progress': path, 'scene': scene.name}
        command = [bpy.app.binary_path, '-b', bpy.data.filepath, '--python-exit-code', '1', '--python',
                   os.path.join(os.path.dirname(__file__), 'background_worker.py'), '--',
                   base64.b64encode(json.dumps(args).encode()).decode()]
        options = {}
        if sys.platform == 'win32':
            options['creationflags'] = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS
        else:
            options['start_new_session'] = True
        try:
            proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL, **options)
        except OSError as e:
            self.report({'ERROR'}, f"eeVR ERROR : {e}")
            return {'CANCELLED'}
        job.start(path, proc.pid, proc, {})
        return {'FINISHED'}


class CancelBackground(Operator):
    """Stop the separate render process. Finished frames are kept"""

    bl_idname = 'eevr.cancel_background'
    bl_label = "Cancel the render process"

    def execute(self, _context):
        if not job.running:
            return {'CANCELLED'}
        data = read_progress(job.path) or {}
        if job.alive:
            if job.proc is not None:
                job.proc.terminate()
            else:
                os.kill(job.pid, signal.SIGTERM)
            limit = time.time() + 5
            while job.alive and time.time() < limit:
                time.sleep(0.05)
        self.remove_leftovers(data)
        job.finish('CANCELLED')
        common.redraw()
        return {'FINISHED'}

    @staticmethod
    def remove_leftovers(data):
        """ Files that only this process wrote and could not remove itself """
        if data.get('pid') != job.pid:
            return
        targets = [(data.get('output', ''), 'partial_'), (data.get('tmpdir', ''), f'temp_img_store_{job.pid}_')]
        for folder, prefix in targets:
            if not os.path.isdir(folder):
                continue
            try:
                for name in os.listdir(folder):
                    if name.startswith(prefix):
                        os.remove(os.path.join(folder, name))
            except OSError as e:
                print('eeVR: at remove temporary file.', e)


def draw_statusbar(self, _context):
    job.draw_statusbar(self.layout)


classes = (RenderBackground, CancelBackground)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    if not bpy.app.background:
        bpy.app.handlers.load_post.append(on_load)
        bpy.types.STATUSBAR_HT_header.append(draw_statusbar)
        bpy.app.timers.register(attach, first_interval=1.0)


def unregister():
    if not bpy.app.background:
        for timer in (tick, attach):
            if bpy.app.timers.is_registered(timer):
                bpy.app.timers.unregister(timer)
        if on_load in bpy.app.handlers.load_post:
            bpy.app.handlers.load_post.remove(on_load)
        bpy.types.STATUSBAR_HT_header.remove(draw_statusbar)
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
