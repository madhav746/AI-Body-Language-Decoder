import os
import subprocess
import sys

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "BodyLanguageDataset")

if not os.path.exists(DATA_PATH):
    print(f"❌ Error: Could not find dataset at: {DATA_PATH}")
    sys.exit()

print(f"--- Scanning {DATA_PATH} for .flv files... ---")
print("--- Re-encoding to H.264 (This will take a few minutes) ---")

files_converted = 0
files_skipped = 0

for root, dirs, files in os.walk(DATA_PATH):
    for file in files:
        if file.endswith(".flv"):
            input_path = os.path.join(root, file)
            output_path = os.path.join(root, file.replace(".flv", ".mp4"))

            # If mp4 exists, we assume it's done
            if os.path.exists(output_path):
                files_skipped += 1
                continue

            try:
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-i", input_path,
                        "-c:v", "libx264",
                        "-preset", "ultrafast",
                        "-an",
                        output_path
                    ],
                    stdout=subprocess.DEVNULL,  # Hide the massive ffmpeg logs
                    stderr=subprocess.DEVNULL,
                    check=True
                )

                # Delete the FLV only if conversion succeeded
                os.remove(input_path)
                files_converted += 1

                if files_converted % 50 == 0:
                    print(f"Converted {files_converted} videos...")

            except subprocess.CalledProcessError:
                print(f"⚠️ Failed to convert: {file}")
            except Exception as e:
                print(f"⚠️ Error on {file}: {e}")

print("-" * 30)
print(f"🎉 DONE!")
print(f"Converted: {files_converted}")
print(f"Skipped (already done): {files_skipped}")