
import gradio as gr
import noisereduce as nr
import numpy as np
import soundfile as sf
import os

def remove_noise(audio):
    if audio is None:
        return None

    sample_rate, data = audio

    data = data.astype(np.float32)

    if data.ndim == 2:
        data = np.mean(data, axis=1)

    cleaned_audio = nr.reduce_noise(
        y=data,
        sr=sample_rate
    )

    output_file = "cleaned_audio.wav"

    sf.write(output_file, cleaned_audio, sample_rate)

    return output_file


demo = gr.Interface(
    fn=remove_noise,
    inputs=gr.Audio(
        type="numpy",
        label="Upload Noisy Audio"
    ),
    outputs=gr.Audio(
        type="filepath",
        label="Cleaned Audio"
    ),
    title="Noise Cancellation Web Application",
    description="Upload an audio file to reduce unwanted background noise."
)

if __name__ == "__main__":
    demo.launch()
