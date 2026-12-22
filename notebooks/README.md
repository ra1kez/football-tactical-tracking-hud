# Google Colab workflow

## Cell 1 — Install dependencies

Clone the repository if needed, then install the requirements:

    !git clone https://github.com/ra1kez/football-tactical-tracking-hud.git
    %cd football-tactical-tracking-hud
    !pip install -q -r requirements.txt

## Cell 2 — API key and input video

Add ROBOFLOW_API_KEY under the Colab Secrets panel and grant notebook access. Do not hardcode the key in a committed notebook.

    from google.colab import userdata, drive
    import os
    os.environ["ROBOFLOW_API_KEY"] = userdata.get("ROBOFLOW_API_KEY")
    drive.mount("/content/drive")
    input_video = "/content/drive/MyDrive/football/ramsey_tracked.mp4"

## Cell 3 — Run and download

    !python src/tracking_pipeline.py --input "{input_video}" --output outputs/ramsey_hud.mp4 --kit-mode dark_vs_white

    from google.colab import files
    files.download("outputs/ramsey_hud.mp4")

Use red_vs_blue for the Arsenal-vs-Leicester style kit contrast. Hosted inference requires network access and consumes API credits. Verify pitch-keypoint ordering against the pitch configuration before interpreting measurements.
