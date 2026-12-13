# Thin shell: all logic lives in the glassbox package (github.com/Lagyamfi/glass-box, pipeline/).
from glassbox.serve.space import demo

demo.queue(default_concurrency_limit=2).launch(show_error=True)
