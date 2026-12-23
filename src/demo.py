"""Optional demo: python demo.py [lora_path]"""
import sys
import gradio as gr
from qwen import load_model, transcribe

proc, model = load_model(sys.argv[1] if len(sys.argv) > 1 else None)
gr.Interface(
    fn=lambda img: transcribe(proc, model, img.convert("RGB")) if img else "",
    inputs=gr.Image(type="pil", label="Photo of a paragraph"),
    outputs=gr.Textbox(label="Transcription", lines=10),
    title="Czech handwriting reader",
).launch(share=True)
