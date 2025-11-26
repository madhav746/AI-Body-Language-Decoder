import sys
import os
import subprocess
import torchvision.transforms.functional as F

sys.modules["torchvision.transforms.functional_tensor"] = F

import ssl

ssl._create_default_https_context = ssl._create_unverified_context

import torch
import torch.nn as nn
from torchvision.transforms import Compose, Lambda, CenterCrop
from pytorchvideo.data.encoded_video import EncodedVideo
from pytorchvideo.transforms import (
    ApplyTransformToKey,
    ShortSideScale,
    UniformTemporalSubsample,
    Normalize
)

# --- CONFIGURATION ---
MODEL_PATH = "model_epoch_5.pth"
VIDEO_PATH = "/Users/madhavkapoor/Documents/bpd/BodyLanguageProject/1002_IWW_ANG_XX.flv"  # Your FLV file
CLASSES = ['anger', 'disgust', 'fear', 'happy', 'neutral', 'sad']


#AUTO-CONVERT VIDEO
def check_and_convert_video(input_path):
    """
    Checks if video needs conversion. If FLV or unreadable,
    converts to a temporary MP4 using FFMPEG.
    """
    filename, ext = os.path.splitext(input_path)
    temp_output = "temp_prediction_video.mp4"

    if ext.lower() == '.flv':
        print(f"⚠️ Detected FLV file. Converting to MP4 for processing...")
        try:
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-i", input_path,
                    "-c:v", "libx264", 
                    "-preset", "ultrafast",
                    "-an",  
                    temp_output
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True
            )
            print("✅ Conversion successful.")
            return temp_output, True 
        except Exception as e:
            print(f"❌ Conversion failed: {e}")
            sys.exit(1)

    return input_path, False  


#MAIN PREDICTION LOGIC
def main():
    # 1. Setup Device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # 2. Load Model
    print("Loading model architecture...")
    model = torch.hub.load('facebookresearch/pytorchvideo', 'i3d_r50', pretrained=True)
    model.blocks[6].proj = nn.Linear(model.blocks[6].proj.in_features, len(CLASSES))

    if not os.path.exists(MODEL_PATH):
        print(f"❌ Error: Model not found at {MODEL_PATH}")
        return

    print(f"Loading weights from {MODEL_PATH}...")
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(checkpoint)
    model = model.to(device)
    model.eval()

    # 3. Handle Video Input
    if not os.path.exists(VIDEO_PATH):
        print(f"❌ Error: Video not found at {VIDEO_PATH}")
        return
    actual_video_path, is_temp_file = check_and_convert_video(VIDEO_PATH)

    # 4. Define Transforms
    mean = [0.45, 0.45, 0.45]
    std = [0.225, 0.225, 0.225]
    transform = ApplyTransformToKey(
        key="video",
        transform=Compose([
            UniformTemporalSubsample(16),
            Lambda(lambda x: x / 255.0),
            Normalize(mean, std),
            ShortSideScale(256),
            CenterCrop(224),
        ]),
    )

    # 5. Run Prediction
    try:
        print(f"Processing video: {actual_video_path}")
        video = EncodedVideo.from_path(actual_video_path)

        video_data = video.get_clip(start_sec=0.0, end_sec=2.0)
        video_data = transform(video_data)

        inputs = video_data["video"].unsqueeze(0).to(device)

        with torch.no_grad():
            preds = model(inputs)

        # 6. Output Results
        post_act = nn.Softmax(dim=1)
        preds = post_act(preds)
        pred_class_index = preds.topk(k=1).indices[0].item()
        pred_class_name = CLASSES[pred_class_index]
        confidence = preds.topk(k=1).values[0].item()

        print("\n" + "=" * 30)
        print(f"PREDICTION: {pred_class_name.upper()}")
        print(f"Confidence: {confidence * 100:.2f}%")
        print("=" * 30)

        print("Detailed Scores:")
        for i, score in enumerate(preds[0]):
            print(f"{CLASSES[i]}: {score.item() * 100:.2f}%")

    except Exception as e:
        print(f"❌ Error during prediction: {e}")

    finally:
        # 7. Cleanup
        if is_temp_file and os.path.exists(actual_video_path):
            print("Cleaning up temporary file...")
            os.remove(actual_video_path)


if __name__ == '__main__':
    main()