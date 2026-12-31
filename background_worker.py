""" Runs inside the separate Blender process started by background.py """

import base64
import importlib
import json
import os
import sys
import time
import traceback

import addon_utils
import bpy
import gpu

args = json.loads(base64.b64decode(sys.argv[sys.argv.index('--') + 1]))
progress = {'pid': os.getpid(), 'state': 'running', 'done': 0, 'total': 0, 'tmpdir': bpy.app.tempdir}


def publish(**values):
    progress.update(values)
    path = args['progress']
    for _ in range(10):
        try:
            with open(path + '.tmp', 'w', encoding='utf-8') as f:
                json.dump(progress, f)
            os.replace(path + '.tmp', path)
            return
        except PermissionError:  # being read right now
            time.sleep(0.02)


def main():
    if hasattr(gpu, 'init'):
        gpu.init()
    if not addon_utils.check(args['package'])[1]:
        addon_utils.enable(args['package'])
    common = importlib.import_module(args['package'] + '.common')
    Renderer = importlib.import_module(args['package'] + '.renderer').Renderer
    common.keep_awake(True)

    scene = bpy.context.scene
    if scene.name != args['scene']:
        raise RuntimeError(f"Active scene is '{scene.name}', expected '{args['scene']}'")
    frames, total = common.frames_to_render(scene)
    existing = total - len(frames)
    publish(done=existing, total=total, output=os.path.dirname(scene.render.frame_path()))
    if not frames:
        return

    renderer = Renderer(bpy.context, True)
    renderer.on_view = lambda: publish(view=progress['view'] + 1)
    recent = []
    try:
        for frame in frames:
            publish(frame=frame, view=0, views=len(renderer.directions), done=existing + renderer.saved)
            started = time.time()
            if scene.frame_current != frame:
                scene.frame_set(frame)
            renderer.run(renderer.render_frame())
            recent = (recent + [time.time() - started])[-20:]
            publish(seconds=sum(recent) / len(recent))
        renderer.run(renderer.finish_saving())
        publish(view=0, done=existing + renderer.saved)
    finally:
        renderer.clean_up(bpy.context)


try:
    main()
    publish(state='done')
except Exception as e:
    publish(state='error', error=str(e) or type(e).__name__, traceback=traceback.format_exc())
    raise
