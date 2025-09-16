# face_trio_test.py
# Requer: face-recognition, dlib, opencv-python, numpy

# Duvidas vá no README

from __future__ import annotations
from pathlib import Path
import argparse
import numpy as np
import cv2
import face_recognition as fr

IMAGES_DIR = Path("images")

def _read_rgb(path: Path):
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(f"Não consegui ler a imagem: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), bgr

def _largest_face_encoding(rgb_img, model: str = "hog"):
    """Retorna (encoding(128,), location(y1,x2,y2,x1)). Pega o MAIOR rosto."""
    locs = fr.face_locations(rgb_img, model=model)
    if not locs:
        return None, None
    # escolhe o maior retângulo
    def area(l): 
        top, right, bottom, left = l
        return max(1, (right-left)) * max(1, (bottom-top))
    loc = max(locs, key=area)
    enc = fr.face_encodings(rgb_img, [loc])
    if not enc:
        return None, None
    return enc[0], loc

def _annotate(bgr_img, loc, label: str):
    t, r, b, l = loc
    cv2.rectangle(bgr_img, (l, t), (r, b), (0, 255, 0), 2)
    cv2.putText(bgr_img, label, (l, max(15, t-8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

def _auto_negative(ref_enc, skip: set[Path], tol: float) -> Path | None:
    """Procura uma imagem com rosto 'diferente' do ref (distância > tol)."""
    for p in sorted(IMAGES_DIR.glob("*")):
        if p in skip or p.suffix.lower() not in {".jpg",".jpeg",".png",".bmp",".webp"}:
            continue
        rgb, _ = _read_rgb(p)
        enc, _ = _largest_face_encoding(rgb)
        if enc is None:
            continue
        # se não bate com a referência, serve como 'diferente'
        dist = np.linalg.norm(ref_enc - enc)
        if dist > tol:
            return p
    return None

def main():
    ap = argparse.ArgumentParser(
        description="Escolhe uma foto como referência e compara com 'mesma pessoa' e 'pessoa diferente'."
    )
    ap.add_argument("--ref",   default=str(IMAGES_DIR / "Mulher_Esquerda.png"))
    ap.add_argument("--same",  default=str(IMAGES_DIR / "Mulher_Direita.png"))
    ap.add_argument("--diff",  default=str(IMAGES_DIR / "elon1.jpg"),
                    help="Foto de pessoa diferente. Se não existir, busco automaticamente.")
    ap.add_argument("--tol",   type=float, default=0.60, help="Tolerância de match (padrão 0.60)")
    ap.add_argument("--model", default="hog", choices=["hog","cnn"], help="Detector de rosto (hog CPU / cnn GPU)")
    ap.add_argument("--show",  action="store_true", help="Mostrar janelas com as três imagens")
    args = ap.parse_args()

    np.set_printoptions(precision=4, suppress=True, linewidth=140)

    # --- Referência ---
    ref_path  = Path(args.ref)
    same_path = Path(args.same)
    diff_path = Path(args.diff)

    rgb_ref,  bgr_ref  = _read_rgb(ref_path)
    ref_enc, ref_loc   = _largest_face_encoding(rgb_ref, model=args.model)
    if ref_enc is None:
        raise RuntimeError(f"Nenhum rosto encontrado na referência: {ref_path}")

    # --- Mesma pessoa ---
    rgb_same, bgr_same = _read_rgb(same_path)
    same_enc, same_loc = _largest_face_encoding(rgb_same, model=args.model)
    if same_enc is None:
        raise RuntimeError(f"Nenhum rosto encontrado na imagem 'mesma pessoa': {same_path}")

    # --- Pessoa diferente (pode ser auto) ---
    if not diff_path.exists():
        auto = _auto_negative(ref_enc, skip={ref_path, same_path}, tol=args.tol)
        if auto is None:
            raise RuntimeError("Não encontrei uma terceira imagem adequada para 'pessoa diferente'.")
        diff_path = auto

    rgb_diff, bgr_diff = _read_rgb(diff_path)
    diff_enc, diff_loc = _largest_face_encoding(rgb_diff, model=args.model)
    if diff_enc is None:
        raise RuntimeError(f"Nenhum rosto encontrado em 'pessoa diferente': {diff_path}")

    # --- Impressão dos vetores (128-d) ---
    print("\n=== VETORES (128-d) ===")
    print(f"[REF]   {ref_path.name} ->\n{ref_enc}\n")
    print(f"[SAME]  {same_path.name} ->\n{same_enc}\n")
    print(f"[DIFF]  {diff_path.name} ->\n{diff_enc}\n")

    # --- Comparações ---
    def dist(a,b): return np.linalg.norm(a-b)
    d_same = dist(ref_enc, same_enc)
    d_diff = dist(ref_enc, diff_enc)

    print("=== COMPARAÇÕES ===")
    print(f"Ref  vs Mesma pessoa : distância = {d_same:.4f} -> match? {d_same < args.tol}")
    print(f"Ref  vs Pessoa dif.  : distância = {d_diff:.4f} -> match? {d_diff < args.tol}")
    print(f"(tolerância usada: {args.tol:.2f}; regra: distância < tolerância => mesmo indivíduo)")

    # --- Mostrar janelas, se pedido ---
    if args.show:
        _annotate(bgr_ref,  ref_loc,  "REF")
        _annotate(bgr_same, same_loc, f"SAME  d={d_same:.3f}")
        _annotate(bgr_diff, diff_loc, f"DIFF  d={d_diff:.3f}")
        cv2.imshow(f"REF - {ref_path.name}",  bgr_ref)
        cv2.imshow(f"SAME - {same_path.name}", bgr_same)
        cv2.imshow(f"DIFF - {diff_path.name}", bgr_diff)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
