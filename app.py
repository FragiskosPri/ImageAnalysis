from flask import Flask, request, jsonify, send_from_directory
import os
from jigsaw_solver import solve_puzzle

app = Flask(__name__)

@app.route('/')
def index():
    return send_from_directory('.', 'demo.html')

@app.route('/doc_imgs/<path:filename>')
def serve_sample(filename):
    return send_from_directory('doc_imgs', filename)

@app.route('/puzzle_output/<path:filename>')
def serve_output(filename):
    return send_from_directory('puzzle_output', filename)

@app.route('/solve', methods=['POST'])
def solve():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
        
    file = request.files['image']
    grid_size = int(request.form.get('grid_size', 5))
    w_math = float(request.form.get('w_math', 0.85))
    w_deep = float(request.form.get('w_deep', 0.15))
    w_heur = float(request.form.get('w_heur', 0.0))

    os.makedirs('input', exist_ok=True)
    img_path = os.path.join('input', file.filename)
    file.save(img_path)

    name_stem = os.path.splitext(file.filename)[0]
    
    try:
        solve_puzzle(img_path, 'puzzle_output', grid_size, grid_size, w_math, w_deep, w_heur)
        
        return jsonify({
            'viz': f'/puzzle_output/{name_stem}/solved_viz.png',
            'pure': f'/puzzle_output/{name_stem}/solved_pure.png',
            'gif': f'/puzzle_output/{name_stem}/process.gif'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)