"""Start a separate Slicer instance, then build after verified assets arrive."""
import pathlib, time
import slicer, qt
root=pathlib.Path(__file__).resolve().parents[1]
started=time.monotonic()
timer=qt.QTimer()
def check():
    if (root/'INPUTS_READY.json').exists():
        timer.stop()
        script=root/'code/build_slicer_scene.py'
        exec(compile(script.read_text(),str(script),'exec'),{'__file__':str(script),'__name__':'__main__'})
    elif time.monotonic()-started>1200:
        timer.stop();slicer.app.exit(2)
timer.connect('timeout()',check)
timer.start(1500)
check()
