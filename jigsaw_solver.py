import numpy as np
import cv2
import glob
import os
import shutil
import argparse
import traceback
import scipy.spatial.distance
from PIL import Image as PILImage
from concurrent.futures import ProcessPoolExecutor

try:
    import torch
    import torchvision.models as models
    import torchvision.transforms as transforms
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3

class PieceVariant:
    def __init__(self, parent_id, rot_idx, img):
        self.parent_id = parent_id
        self.rot_idx = rot_idx
        self.img = img
        self.h, self.w = img.shape[:2]
        self.lab = cv2.cvtColor(self.img.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
        
        self.b = {
            UP: self.lab[0, :, :].flatten(),
            DOWN: self.lab[-1, :, :].flatten(),
            LEFT: self.lab[:, 0, :].flatten(),
            RIGHT: self.lab[:, -1, :].flatten()
        }
        self.p = {
            UP: 2.0 * self.b[UP] - self.lab[1, :, :].flatten(),
            DOWN: 2.0 * self.b[DOWN] - self.lab[-2, :, :].flatten(),
            LEFT: 2.0 * self.b[LEFT] - self.lab[:, 1, :].flatten(),
            RIGHT: 2.0 * self.b[RIGHT] - self.lab[:, -2, :].flatten()
        }
        
        self.hists = {}
        d_hist = max(1, min(4, self.h // 2))
        crops = {
            UP: self.img[0:d_hist, :, :],
            DOWN: self.img[-d_hist:, :, :],
            LEFT: self.img[:, 0:d_hist, :],
            RIGHT: self.img[:, -d_hist:, :]
        }
        
        blocks = 4
        for s, crop in crops.items():
            ch, cw = crop.shape[:2]
            hist_features = []
            for i in range(blocks):
                if s in [UP, DOWN]:
                    start = i * (cw // blocks)
                    end = (i + 1) * (cw // blocks) if i < blocks - 1 else cw
                    sub_crop = crop[:, start:end, :]
                else:
                    start = i * (ch // blocks)
                    end = (i + 1) * (ch // blocks) if i < blocks - 1 else ch
                    sub_crop = crop[start:end, :, :]
                    
                hist = cv2.calcHist([sub_crop], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
                cv2.normalize(hist, hist)
                hist_features.extend(hist.flatten())
            self.hists[s] = np.array(hist_features)

    def get_crop(self, side):
        d = min(32, self.h, self.w)
        if side == UP: return self.img[0:d, :, :]
        if side == DOWN: return self.img[-d:, :, :]
        if side == LEFT: return self.img[:, 0:d, :]
        if side == RIGHT: return self.img[:, -d:, :]

class Piece:
    def __init__(self, uid, img_data):
        self.uid = uid
        self.variants = []
        for r in range(4):
            rot_img = np.rot90(img_data, k=-r)
            self.variants.append(PieceVariant(uid, r, rot_img))

class PuzzleGenerator:
    @staticmethod
    def prepare_pieces(img_path, rows, cols):
        full = cv2.imread(img_path)
        if full is None: return None
        
        size = min(full.shape[0] // rows, full.shape[1] // cols)
        h_p, w_p = size * rows, size * cols
        
        start_y = (full.shape[0] - h_p) // 2
        start_x = (full.shape[1] - w_p) // 2
        full = full[start_y:start_y+h_p, start_x:start_x+w_p]
        
        ph, pw = size, size
        
        pieces = []
        for i in range(rows * cols):
            r, c = i // cols, i % cols
            tile = full[r * ph:(r + 1) * ph, c * pw:(c + 1) * pw]
            p_obj = Piece(i, tile)
            rr = np.random.randint(0, 4)
            p_obj.variants = p_obj.variants[rr:] + p_obj.variants[:rr]
            pieces.append(p_obj)
            
        np.random.shuffle(pieces)
        return pieces

class FeatureExtractor:
    def __init__(self):
        self.device = torch.device("cpu")
        self.model = None
        if HAS_TORCH:
            try:
                try:
                    weights = models.ResNet18_Weights.IMAGENET1K_V1
                    base = models.resnet18(weights=weights)
                except AttributeError:
                    base = models.resnet18(pretrained=True)
                
                self.model = torch.nn.Sequential(*(list(base.children())[:-1]))
                self.model.to(self.device).eval()
                self.transform = transforms.Compose([
                    transforms.ToPILImage(),
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ])
            except Exception:
                pass

    def compute(self, variants):
        if self.model is None: return None
        crops = []
        for v in variants:
            for s in [UP, DOWN, LEFT, RIGHT]:
                crops.append(self.transform(v.get_crop(s)))
        
        feats = []
        bs = 64
        with torch.no_grad():
            for i in range(0, len(crops), bs):
                batch = torch.stack(crops[i:i+bs])
                out = self.model(batch)
                feats.append(out.flatten(start_dim=1))
        return torch.cat(feats).numpy().reshape(len(variants), 4, -1)

class CompatibilityEngine:
    def __init__(self, variants, w_math=0.85, w_deep=0.15, w_heuristic=0.0):
        self.vars = variants
        self.extractor = FeatureExtractor()
        self.w_math = w_math
        self.w_deep = w_deep
        self.w_heuristic = w_heuristic

    def calculate(self):
        def calc_dist(s1, s2):
            p1 = np.array([v.p[s1] for v in self.vars])
            b2 = np.array([v.b[s2] for v in self.vars])
            return scipy.spatial.distance.cdist(p1, b2, 'sqeuclidean')

        def calc_heuristic_dist(s1, s2):
            h1 = np.array([v.hists[s1] for v in self.vars])
            h2 = np.array([v.hists[s2] for v in self.vars])
            return scipy.spatial.distance.cdist(h1, h2, 'euclidean')

        pairs = [(UP, DOWN), (DOWN, UP), (LEFT, RIGHT), (RIGHT, LEFT)]
        mats = []
        
        deep_feats = self.extractor.compute(self.vars)
        
        for s1, s2 in pairs:
            dist_math = calc_dist(s1, s2)
            med_math = np.median(dist_math, axis=1, keepdims=True) + 1e-5
            norm_math = dist_math / med_math

            dist_heur = calc_heuristic_dist(s1, s2)
            med_heur = np.median(dist_heur, axis=1, keepdims=True) + 1e-5
            norm_heur = dist_heur / med_heur

            if deep_feats is not None:
                dist_deep = scipy.spatial.distance.cdist(deep_feats[:, s1], deep_feats[:, s2], 'cosine')
                med_deep = np.median(dist_deep, axis=1, keepdims=True) + 1e-5
                norm_deep = dist_deep / med_deep
            else:
                norm_deep = np.zeros_like(norm_math)
                
            combined = (norm_math * self.w_math) + (norm_deep * self.w_deep) + (norm_heur * self.w_heuristic)
            mats.append(combined)
            
        return mats

class IslandAssembler:
    def __init__(self, pieces, rows, cols):
        self.pieces = pieces
        self.rows = rows
        self.cols = cols
        self.n = len(pieces)
        self.parent = np.arange(self.n)
        self.islands = {i: {(0, 0): (i, 0)} for i in range(self.n)}
        self.ph = pieces[0].variants[0].h
        self.pw = pieces[0].variants[0].w

    def find(self, i):
        path = []
        while self.parent[i] != i:
            path.append(i)
            i = self.parent[i]
        for p in path: self.parent[p] = i
        return i

    def merge(self, u_vidx, v_vidx, side):
        uid, urot = u_vidx // 4, u_vidx % 4
        vid, vrot = v_vidx // 4, v_vidx % 4
        root_u = self.find(uid)
        root_v = self.find(vid)
        if root_u == root_v: return False 
        
        isl_u = self.islands.get(root_u, {})
        isl_v = self.islands.get(root_v, {})
        if not isl_u or not isl_v: return False
        
        u_loc, u_curr_rot = next(((k, v[1]) for k, v in isl_u.items() if v[0] == uid), (None, None))
        if u_curr_rot != urot: return False
        
        v_loc, v_curr_rot = next(((k, v[1]) for k, v in isl_v.items() if v[0] == vid), (None, None))
        if v_loc is None: return False

        delta_rot = (vrot - v_curr_rot) % 4
        rotated_isl_v = {}
        for (r, c), (pid, pr) in isl_v.items():
            if delta_rot == 0: nr, nc = r, c
            elif delta_rot == 1: nr, nc = c, -r
            elif delta_rot == 2: nr, nc = -r, -c
            elif delta_rot == 3: nr, nc = -c, r
            rotated_isl_v[(nr, nc)] = (pid, (pr + delta_rot) % 4)
            
        if delta_rot == 0: vr_rot, vc_rot = v_loc
        elif delta_rot == 1: vr_rot, vc_rot = v_loc[1], -v_loc[0]
        elif delta_rot == 2: vr_rot, vc_rot = -v_loc[0], -v_loc[1]
        elif delta_rot == 3: vr_rot, vc_rot = -v_loc[1], v_loc[0]
        
        dr, dc = {UP: (-1, 0), DOWN: (1, 0), LEFT: (0, -1), RIGHT: (0, 1)}[side]
        target_r, target_c = u_loc[0] + dr, u_loc[1] + dc
        offset_r, offset_c = target_r - vr_rot, target_c - vc_rot
        
        final_v_cells = {}
        for (r, c), data in rotated_isl_v.items():
            final_v_cells[(r + offset_r, c + offset_c)] = data
            
        all_cells = list(isl_u.keys()) + list(final_v_cells.keys())
        rs, cs = [p[0] for p in all_cells], [p[1] for p in all_cells]
        
        if (max(rs) - min(rs) + 1) > self.rows: return False
        if (max(cs) - min(cs) + 1) > self.cols: return False
        if not set(isl_u.keys()).isdisjoint(final_v_cells.keys()): return False
        
        self.parent[root_v] = root_u
        isl_u.update(final_v_cells)
        del self.islands[root_v]
        return True

    def render_annotated(self, min_pieces=1):
        active_islands = [c for c in self.islands.values() if len(c) >= min_pieces]
        active_islands.sort(key=len, reverse=True)
        
        margin, gap = 40, 60
        max_w = max(1200, self.cols * self.pw * 2) 
        placements, curr_x, curr_y, row_h = [], margin, margin, 0
        
        for cluster in active_islands:
            rs, cs = [k[0] for k in cluster], [k[1] for k in cluster]
            h_isl = (max(rs) - min(rs) + 1) * self.ph
            w_isl = (max(cs) - min(cs) + 1) * self.pw
            if curr_x + w_isl + margin > max_w:
                curr_x = margin
                curr_y += row_h + gap
                row_h = 0
            placements.append({
                'cluster': cluster, 'dest_x': curr_x, 'dest_y': curr_y,
                'min_r': min(rs), 'min_c': min(cs), 'h': h_isl, 'w': w_isl
            })
            curr_x += w_isl + gap
            row_h = max(row_h, h_isl)
            
        final_h = curr_y + row_h + margin
        canvas = np.zeros((final_h, max_w, 3), dtype=np.uint8) + 30 
        
        for i, item in enumerate(placements):
            dx, dy = item['dest_x'], item['dest_y']
            for (r, c), (pid, rot) in item['cluster'].items():
                y = dy + (r - item['min_r']) * self.ph
                x = dx + (c - item['min_c']) * self.pw
                if y + self.ph <= final_h and x + self.pw <= max_w:
                    img = self.pieces[pid].variants[rot].img
                    canvas[y:y+self.ph, x:x+self.pw] = img
                    cv2.rectangle(canvas, (x, y), (x+self.pw, y+self.ph), (20, 20, 20), 1)
            
            cv2.rectangle(canvas, (dx, dy), (dx+item['w'], dy+item['h']), (200, 200, 200), 2)
            label = f"Island {i+1} ({len(item['cluster'])} pcs)"
            font = cv2.FONT_HERSHEY_SIMPLEX
            lx, ly = dx, dy - 10
            if ly < 20: ly = dy + 20
            (text_w, text_h), _ = cv2.getTextSize(label, font, 0.6, 2)
            cv2.rectangle(canvas, (lx-2, ly-text_h-2), (lx+text_w+2, ly+2), (0, 0, 0), -1)
            cv2.putText(canvas, label, (lx, ly), font, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
        return canvas

    def render_final(self):
        if not self.islands: return None
        root = max(self.islands, key=lambda k: len(self.islands[k]))
        cl = self.islands[root]
        rs, cs = [k[0] for k in cl], [k[1] for k in cl]
        mr, mR, mc, mC = min(rs), max(rs), min(cs), max(cs)
        h, w = (mR - mr + 1) * self.ph, (mC - mc + 1) * self.pw
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        for (r, c), (pid, rot) in cl.items():
            y_start, x_start = (r-mr)*self.ph, (c-mc)*self.pw
            canvas[y_start:y_start+self.ph, x_start:x_start+self.pw] = self.pieces[pid].variants[rot].img
        return canvas

class Evaluator:
    @staticmethod
    def evaluate(manager, rows, cols):
        if not manager.islands: return
        root = max(manager.islands, key=lambda k: len(manager.islands[k]))
        cluster = manager.islands[root]
        grid = {}
        for (r, c), (pid, rot) in cluster.items():
            original_uid = manager.pieces[pid].uid
            original_rot = manager.pieces[pid].variants[rot].rot_idx
            grid[(r, c)] = (original_uid, original_rot)

        correct, total = 0, 0
        
        def orig_vec(dr, dc, rot_val):
            for _ in range(rot_val):
                dr, dc = -dc, dr
            return dr, dc

        for (r, c), (u, r_u) in grid.items():
            if (r, c+1) in grid:
                v, r_v = grid[(r, c+1)]
                if r_u == r_v:
                    dr_o, dc_o = orig_vec(0, 1, r_u)
                    if (v // cols) - (u // cols) == dr_o and (v % cols) - (u % cols) == dc_o:
                        correct += 1
                total += 1
            
            if (r+1, c) in grid:
                v, r_v = grid[(r+1, c)]
                if r_u == r_v:
                    dr_o, dc_o = orig_vec(1, 0, r_u)
                    if (v // cols) - (u // cols) == dr_o and (v % cols) - (u % cols) == dc_o:
                        correct += 1
                total += 1

        acc = (correct / total) * 100 if total > 0 else 0
        print(f"Cluster Coverage: {len(cluster)}/{rows*cols}")
        print(f"Neighbor Accuracy: {acc:.2f}%")

def solve_puzzle(img_path, output_root, rows, cols, w_math, w_deep, w_heur):
    filename = os.path.basename(img_path)
    name_stem = os.path.splitext(filename)[0]
    out_dir = os.path.join(output_root, name_stem)
    
    if os.path.exists(out_dir): shutil.rmtree(out_dir)
    os.makedirs(out_dir)
    print(f"Processing: {filename} -> {out_dir}")
    
    pieces = PuzzleGenerator.prepare_pieces(img_path, rows, cols)
    if not pieces: return

    all_vars = [v for p in pieces for v in p.variants]
    engine = CompatibilityEngine(all_vars, w_math, w_deep, w_heur)
    mats = engine.calculate()
    
    assembler = IslandAssembler(pieces, rows, cols)
    frames = []
    
    init_img = assembler.render_annotated(1)
    if init_img.size > 0:
        frames.append(PILImage.fromarray(cv2.cvtColor(init_img, cv2.COLOR_BGR2RGB)).resize((800, 800)))

    stages = [(0.80, True), (0.90, True), (0.95, True), (1.00, False)]
    for ratio_thresh, enforce_mutual in stages:
        edges = []
        for s, mat in enumerate(mats):
            for u in range(len(all_vars)):
                v = np.argmin(mat[u])
                score_best = mat[u, v]
                
                row_sorted = np.partition(mat[u], 1)
                score_second = row_sorted[1]
                ratio = score_best / (score_second + 1e-9)
                
                if ratio > ratio_thresh: continue 
                
                if enforce_mutual:
                    best_match_for_v = np.argmin(mat[:, v])
                    if best_match_for_v != u: continue
                
                if (u // 4) == (v // 4): continue
                edges.append((score_best, u, v, s))
                
        edges.sort(key=lambda x: x[0])
        merges = 0
        for score, u, v, side in edges:
            if assembler.merge(u, v, side):
                merges += 1
                if len(assembler.islands) < 20 or merges % 3 == 0:
                    img = assembler.render_annotated(min_pieces=2)
                    if img.size > 0:
                        frames.append(PILImage.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).resize((1000, 800)))
        if len(assembler.islands) == 1: break

    final = assembler.render_annotated(min_pieces=1)
    if final.size > 0:
        cv2.imwrite(os.path.join(out_dir, "solved_viz.png"), final)
    
    pure_final = assembler.render_final()
    if pure_final is not None and pure_final.size > 0:
        cv2.imwrite(os.path.join(out_dir, "solved_pure.png"), pure_final)
    
    if frames and final.size > 0:
        frames.append(PILImage.fromarray(cv2.cvtColor(final, cv2.COLOR_BGR2RGB)).resize((1000, 800)))
        for _ in range(20): frames.append(frames[-1])
        frames[0].save(os.path.join(out_dir, "process.gif"), save_all=True, append_images=frames[1:], duration=120, loop=0)
    
    Evaluator.evaluate(assembler, rows, cols)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input_dir", type=str, default="input")
    p.add_argument("--grid_size", type=int, default=5)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--w_math", type=float, default=0.85)
    p.add_argument("--w_deep", type=float, default=0.15)
    p.add_argument("--w_heur", type=float, default=0.0)
    args = p.parse_args()
    
    os.makedirs(args.input_dir, exist_ok=True)
    
    exts = ["*.jpg", "*.jpeg", "*.png", "*.bmp"]
    files = []
    for e in exts: files.extend(glob.glob(os.path.join(args.input_dir, e)))
    
    if not files:
        dummy = np.zeros((500, 500, 3), dtype=np.uint8)
        cv2.rectangle(dummy, (50, 50), (450, 450), (200, 50, 50), -1)
        cv2.circle(dummy, (250, 250), 100, (50, 200, 50), -1)
        dummy_path = os.path.join(args.input_dir, "dummy_image.jpg")
        cv2.imwrite(dummy_path, dummy)
        files.append(dummy_path)

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(solve_puzzle, f, "puzzle_output", args.grid_size, args.grid_size, args.w_math, args.w_deep, args.w_heur) for f in files]
        for f in futures:
            try: f.result()
            except Exception as e:
                traceback.print_exc()

if __name__ == "__main__":
    main()