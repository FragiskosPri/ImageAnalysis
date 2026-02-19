# Puzzle Reconstruction

Final project for the "Image Analysis" course (2025-2026) at the University of Piraeus.

This system automatically solves image jigsaw puzzles (handling both shuffled positions and random rotations) using a hybrid computer vision pipeline:

*   **Classical Vision:** Asymmetric Linear Prediction (MGC) and Spatial LAB Color Histograms.
*   **Deep Learning:** ResNet-18 semantic feature extraction (512-d vectors).
*   **Global Reconstruction:** Greedy "Island Building" algorithm using a Kruskal-like approach and Lowe's Ratio Test.

## Prerequisites & Installation

Requires Python 3.8+.

Install the required dependencies:
```bash
pip install flask numpy opencv-python scipy torch torchvision pillow
```

# How to run

The project includes a fully interactive Web UI served by a lightweight Flask backend.

Start the local server:
```bash
python app.py
```

Open your web browser and navigate to:

[http://127.0.0.1:5000](http://127.0.0.1:5000)

In the UI:

1.  Upload an image.
2.  Select the Grid Size (e.g., 5 for a 5x5 grid).
3.  Choose your preferred Weight Profile (Math vs. AI).
4.  Click **Execute Python Pipeline** to view the reconstruction process, final image, and history.

## Project Structure

*   `jigsaw_solver.py`: Core algorithm (Feature Extraction, Compatibility Engine, Island Assembler).
*   `app.py`: Lightweight Flask API bridging the Python core with the frontend.
*   `demo.html`: The Web UI, including the interactive demo and theoretical documentation.
*   `input/`: Temporary storage for uploaded images.
*   `puzzle_output/`: Output directory containing generated GIFs and solved images (organized by timestamp).
*   `doc_imgs/`: Contains reference images used in the HTML documentation.

## Contributors

| Name | ID |
| :--- | :--- |
| Fragkiskos Printezis | P22235 |
| Georgios Korobilis | P22075 |
| Georgios Zouboulidis | P22048 |