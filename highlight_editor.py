#!/usr/bin/env python3
"""
FiveM Highlight Beat Editor
---------------------------
Monta um highlight sincronizando as KILLS com as BATIDAS da música.

 - Saída: 1920x1080, 60 fps, H.264 a 80 Mbps (CBR => nunca abaixo de 80 Mbps)
 - Começa em tela preta com fade-in e termina com fade-out para preto
 - Transições entre clipes configuráveis (máximo 10 s)

Uso:
    python highlight_editor.py                 -> abre a interface gráfica
    python highlight_editor.py --music musica.mp3 --clips pasta_com_clipes -o saida.mp4
"""
import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

W, H, FPS = 1920, 1080, 60
SR = 22050
HOP = 128
MAX_TRANSITION = 10.0
VIDEO_EXT = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".ts", ".m4v"}
TRANSITIONS = ["fade", "fadeblack", "fadewhite", "dissolve", "slideleft", "slideright",
               "slideup", "wipeleft", "wiperight", "circleopen", "circleclose",
               "zoomin", "pixelize", "radial", "smoothleft", "random", "corte seco"]
SAFE_RANDOM = ["fade", "fadeblack", "dissolve", "slideleft", "slideright", "wipeleft",
               "circleopen", "zoomin", "radial", "smoothleft"]

def _find_tool(name):
    base = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).parent
    exe = name + (".exe" if os.name == "nt" else "")
    for d in (base, base / "ffmpeg", base / "bin"):
        if (d / exe).exists():
            return str(d / exe)
    return shutil.which(name)


FFMPEG = _find_tool("ffmpeg") or "ffmpeg"
FFPROBE = _find_tool("ffprobe") or "ffprobe"
_KW = {"creationflags": 0x08000000} if os.name == "nt" else {}  # sem janela de console


# ----------------------------------------------------------------------------
# Utilidades de mídia
# ----------------------------------------------------------------------------
def check_ffmpeg():
    if not (_find_tool("ffmpeg") and _find_tool("ffprobe")):
        raise RuntimeError("ffmpeg.exe / ffprobe.exe não encontrados. Deixe os dois na mesma "
                           "pasta do programa.")


def media_duration(path):
    out = subprocess.run([FFPROBE, "-v", "error", "-show_entries", "format=duration",
                          "-of", "default=nw=1:nk=1", str(path)],
                         capture_output=True, text=True, **_KW).stdout.strip()
    return float(out)


def decode_audio(path, sr=SR):
    cmd = [FFMPEG, "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr),
           "-f", "f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, **_KW).stdout
    return np.frombuffer(raw, dtype=np.float32)


def onset_envelope(y, n_fft=1024, hop=HOP):
    """Fluxo espectral (aumento de energia por frame), só com numpy."""
    if y.size < n_fft * 2:
        return np.zeros(1)
    win = np.hanning(n_fft).astype(np.float32)
    n_frames = 1 + (y.size - n_fft) // hop
    env = np.zeros(n_frames, dtype=np.float32)
    prev = None
    step = 2000
    for a in range(0, n_frames, step):
        idx = np.arange(a, min(a + step, n_frames))
        frames = y[idx[:, None] * hop + np.arange(n_fft)[None, :]] * win
        mag = np.log1p(100.0 * np.abs(np.fft.rfft(frames, axis=1))).astype(np.float32)
        if prev is None:
            d = np.concatenate([[0.0], np.maximum(np.diff(mag, axis=0), 0).mean(axis=1)])
        else:
            d = np.maximum(np.diff(np.vstack([prev, mag]), axis=0), 0).mean(axis=1)
        env[idx] = d
        prev = mag[-1:]
    return env


def analyze_music(path):
    """Retorna (bpm, tempo de cada batida em segundos). Rastreador estilo Ellis (DP)."""
    y = decode_audio(path)
    if y.size == 0:
        raise RuntimeError("Não consegui ler o áudio da música.")
    fps = SR / HOP
    env = onset_envelope(y)
    env = env - np.convolve(env, np.ones(int(fps)) / int(fps), mode="same")   # tira tendência
    env = np.maximum(env, 0)
    env = env / (env.std() + 1e-9)

    # tempo por autocorrelação, com preferência por ~120 BPM
    lags = np.arange(int(fps * 60 / 200), int(fps * 60 / 60) + 1)
    n = len(env)
    f = np.fft.rfft(env, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[: n]
    bpms = 60 * fps / lags
    prior = np.exp(-0.5 * (np.log2(bpms / 120.0) / 1.0) ** 2)
    period = lags[int(np.argmax(ac[lags] * prior))]
    bpm = 60 * fps / period

    # programação dinâmica para achar a sequência de batidas
    tight = 100.0
    taus = np.arange(int(round(period / 2)), int(round(period * 2)) + 1)
    pen = -tight * np.log(taus / period) ** 2
    score = env.copy()
    back = np.full(n, -1)
    for t in range(n):
        lo = t - taus[-1]
        if t - taus[0] < 0:
            continue
        cand_idx = t - taus
        valid = cand_idx >= 0
        if not valid.any():
            continue
        vals = score[cand_idx[valid]] + pen[valid]
        j = int(np.argmax(vals))
        score[t] = env[t] + vals[j]
        back[t] = cand_idx[valid][j]
    # começa pelo último máximo local forte
    last = int(np.argmax(score[int(n * 0.9):]) + int(n * 0.9)) if n > 10 else n - 1
    beats = [last]
    while back[beats[-1]] >= 0:
        beats.append(int(back[beats[-1]]))
    beats = np.array(beats[::-1])
    # refina cada batida para o pico real do envelope (±1/8 do período)
    w = max(1, int(period / 8))
    ref = []
    for bt in beats:
        a, b = max(bt - w, 0), min(bt + w + 1, n)
        ref.append(a + int(np.argmax(env[a:b])))
    times = np.array(ref) / fps + 512 / SR      # centro da janela de 1024
    return float(bpm), times


def detect_kill(path, duration):
    """Heurística: o maior transiente sonoro do clipe (normalmente o tiro/kill).
    Para kills diferentes disso, ajuste manualmente."""
    y = decode_audio(path)
    if y.size < SR:
        return round(duration * 0.6, 3)
    env = onset_envelope(y)
    skip = int(0.05 * SR / HOP)
    if env.size > skip + 1:
        env[:skip] = 0
    t = float((int(np.argmax(env)) * HOP + 512) / SR)
    return round(min(max(t, 0.0), duration), 3)


# ----------------------------------------------------------------------------
# Planejamento da linha do tempo
# ----------------------------------------------------------------------------
@dataclass
class Options:
    beats_per_cut: int = 4        # duração de cada clipe, em batidas
    pre_beats: int = 2            # quantas batidas ANTES da kill aparecem
    transition: float = 0.3       # segundos (0 = corte seco, máx. 10)
    transition_type: str = "fade"
    fade_in: float = 2.0
    fade_out: float = 2.0
    bitrate_mbps: int = 80
    encoder: str = "x264"         # x264 | nvenc
    music_start: float = 0.0
    seed: int = 7


def build_plan(clips, beats, o, log=print):
    """clips: lista de (path, duração, kill_s). Devolve (segmentos, total, t)."""
    beats = beats[beats >= o.music_start - 1e-3]
    bpc = max(1, int(o.beats_per_cut))
    n_fit = (len(beats) - 1) // bpc
    if n_fit < 1:
        raise RuntimeError("A música (a partir do ponto inicial) tem batidas insuficientes.")
    n = min(len(clips), n_fit)
    if n < len(clips):
        log(f"Aviso: a música só comporta {n} dos {len(clips)} clipes; os últimos foram ignorados.")
    b = beats - beats[0]

    t = max(0.0, min(float(o.transition), MAX_TRANSITION))
    shortest = min(b[(i + 1) * bpc] - b[i * bpc] for i in range(n))
    if t > shortest / 2:
        t = shortest / 2
        log(f"Aviso: transição reduzida para {t:.2f}s (limite pela duração de cada corte).")
    if t < 0.02:
        t = 0.0

    segs = []
    for i in range(n):
        path, cdur, kill = clips[i]
        s = i * bpc
        n_start, n_end = b[s], b[s + bpc]
        lead = t if (i > 0 and t > 0) else 0.0
        dur = n_end - n_start + lead
        pre = min(o.pre_beats, bpc - 1)
        while True:
            pre_time = b[s + pre] - b[s]
            src_start = kill - (pre_time + lead)
            if src_start >= 0 or pre == 0:
                break
            pre -= 1
        pad = 0.0
        if src_start < 0:           # kill muito no começo do clipe: congela o 1º frame
            pad = -src_start
            src_start = 0.0
        segs.append(dict(path=path, n_start=n_start, n_end=n_end, dur=dur, src_start=src_start,
                         pad=pad, read=max(dur - pad, 0.2) + 0.1, kill_t=b[s + pre], pre=pre))
    return segs, float(b[n * bpc]), t


def build_filter(segs, total, t, o):
    rng = random.Random(o.seed)
    parts = []
    for i, sg in enumerate(segs):
        parts.append(
            f"[{i}:v]fps={FPS},scale={W}:{H}:force_original_aspect_ratio=decrease:flags=lanczos,"
            f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:black,setsar=1,format=yuv420p,setpts=PTS-STARTPTS,"
            f"tpad=start_duration={sg['pad']:.4f}:start_mode=clone:stop_duration={sg['dur']:.3f}:stop_mode=clone,"
            f"trim=duration={sg['dur']:.4f},setpts=PTS-STARTPTS[v{i}]")
    if len(segs) == 1:
        cur = "v0"
    elif t == 0:
        parts.append("".join(f"[v{i}]" for i in range(len(segs))) + f"concat=n={len(segs)}:v=1:a=0[cat]")
        cur = "cat"
    else:
        cur = "v0"
        for i in range(1, len(segs)):
            tr = o.transition_type
            if tr == "random":
                tr = rng.choice(SAFE_RANDOM)
            parts.append(f"[{cur}][v{i}]xfade=transition={tr}:duration={t:.4f}:"
                         f"offset={segs[i]['n_start'] - t:.4f}[x{i}]")
            cur = f"x{i}"
    fin = min(o.fade_in, total / 2)
    fout = min(o.fade_out, total / 2)
    parts.append(f"[{cur}]fade=t=in:st=0:d={fin:.3f}:color=black,"
                 f"fade=t=out:st={total - fout:.3f}:d={fout:.3f}:color=black,format=yuv420p[vout]")
    m = len(segs)
    parts.append(f"[{m}:a]aresample=48000,aformat=channel_layouts=stereo,"
                 f"atrim=duration={total:.4f},afade=t=in:st=0:d={min(fin, 1.5):.3f},"
                 f"afade=t=out:st={total - fout:.3f}:d={fout:.3f}[aout]")
    return ";".join(parts)


def encoder_args(o):
    # margem de +5% para o arquivo final medir >= alvo (o CBR tem uma rampa no início)
    kbps = int(o.bitrate_mbps * 1000 * 1.05)
    br = f"{kbps}k"
    buf = f"{kbps * 2}k"
    if o.encoder == "nvenc":
        v = ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "cbr", "-b:v", br, "-minrate", br,
             "-maxrate", br, "-bufsize", buf, "-profile:v", "high"]
    else:
        # nal-hrd=cbr + minrate = maxrate => bitrate nunca fica abaixo do alvo
        v = ["-c:v", "libx264", "-preset", "medium", "-profile:v", "high", "-b:v", br,
             "-minrate", br, "-maxrate", br, "-bufsize", buf, "-x264-params", "nal-hrd=cbr"]
    return v + ["-pix_fmt", "yuv420p", "-r", str(FPS), "-g", "120",
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                "-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-movflags", "+faststart"]


# ----------------------------------------------------------------------------
# Renderização
# ----------------------------------------------------------------------------
def render(music, clips, out_path, o, progress=lambda f: None, log=print, beats=None):
    """clips: lista de (path, kill_s). Cada clipe recebe sua duração via ffprobe."""
    check_ffmpeg()
    if beats is None:
        log("Analisando batidas da música...")
        bpm, beats = analyze_music(music)
        log(f"BPM estimado: {bpm:.1f} ({len(beats)} batidas)")
    full = [(p, media_duration(p), k) for p, k in clips]
    segs, total, t = build_plan(full, beats, o, log)
    log(f"{len(segs)} clipes | duração final {total:.1f}s | transição {t:.2f}s")

    graph = build_filter(segs, total, t, o)
    cmd = [FFMPEG, "-y", "-hide_banner", "-loglevel", "warning", "-progress", "pipe:1", "-nostats"]
    for sg in segs:
        cmd += ["-ss", f"{sg['src_start']:.4f}", "-t", f"{sg['read']:.4f}", "-i", str(sg["path"])]
    cmd += ["-ss", f"{max(beats[beats >= o.music_start - 1e-3][0], 0):.4f}", "-i", str(music)]

    tmp = None
    if len(graph) > 20000:
        tmp = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8")
        tmp.write(graph)
        tmp.close()
        cmd += ["-filter_complex_script", tmp.name]
    else:
        cmd += ["-filter_complex", graph]
    cmd += ["-map", "[vout]", "-map", "[aout]", "-t", f"{total:.4f}"] + encoder_args(o) + [str(out_path)]

    log("Renderizando 1080p60 @ %d Mbps..." % o.bitrate_mbps)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace", **_KW)
    tail = []
    for line in proc.stdout:
        line = line.strip()
        m = re.match(r"out_time_(?:us|ms)=(\d+)", line)
        if m:
            progress(min(int(m.group(1)) / 1e6 / total, 1.0))
        elif "=" not in line and line:
            tail.append(line)
            tail = tail[-25:]
    proc.wait()
    if tmp:
        os.unlink(tmp.name)
    if proc.returncode != 0:
        raise RuntimeError("FFmpeg falhou:\n" + "\n".join(tail))
    progress(1.0)
    log(f"Pronto! Arquivo salvo em: {out_path}")
    return out_path


# ----------------------------------------------------------------------------
# Interface gráfica
# ----------------------------------------------------------------------------
def run_gui():
    import tkinter as tk
    from tkinter import filedialog, messagebox, simpledialog, ttk

    root = tk.Tk()
    root.title("FiveM Highlight Beat Editor")
    root.geometry("860x700")
    clips = []          # dicts: path, dur, kill
    beats_cache = {}

    music_var = tk.StringVar()
    info_var = tk.StringVar(value="Escolha a música e adicione os clipes.")

    def log(msg):
        root.after(0, lambda: info_var.set(msg))

    top = ttk.LabelFrame(root, text="1) Música")
    top.pack(fill="x", padx=10, pady=6)
    ttk.Entry(top, textvariable=music_var).pack(side="left", fill="x", expand=True, padx=6, pady=6)
    ttk.Button(top, text="Escolher...", command=lambda: music_var.set(
        filedialog.askopenfilename(filetypes=[("Áudio", "*.mp3 *.wav *.flac *.m4a *.ogg *.aac"),
                                              ("Todos", "*.*")]) or music_var.get())
               ).pack(side="left", padx=6)

    mid = ttk.LabelFrame(root, text="2) Clipes (ordem = ordem no vídeo) — dê duplo clique em um clipe para editar o segundo da kill")
    mid.pack(fill="both", expand=True, padx=10, pady=6)
    tree = ttk.Treeview(mid, columns=("file", "dur", "kill"), show="headings", height=9)
    for c, txt, w in (("file", "Arquivo", 520), ("dur", "Duração (s)", 100), ("kill", "Kill em (s)", 100)):
        tree.heading(c, text=txt)
        tree.column(c, width=w, anchor="w" if c == "file" else "center")
    tree.pack(side="left", fill="both", expand=True, padx=6, pady=6)
    btns = ttk.Frame(mid)
    btns.pack(side="left", fill="y", padx=6)

    def refresh():
        tree.delete(*tree.get_children())
        for i, c in enumerate(clips):
            k = "—" if c["kill"] is None else f"{c['kill']:.2f}"
            tree.insert("", "end", iid=str(i), values=(os.path.basename(c["path"]), f"{c['dur']:.1f}", k))

    def add_clips():
        files = filedialog.askopenfilenames(filetypes=[("Vídeos", " ".join("*" + e for e in VIDEO_EXT)),
                                                       ("Todos", "*.*")])
        for f in files:
            try:
                clips.append(dict(path=f, dur=media_duration(f), kill=None))
            except Exception:
                messagebox.showerror("Erro", f"Não consegui ler {f}")
        refresh()

    def selected():
        s = tree.selection()
        return int(s[0]) if s else None

    def remove():
        i = selected()
        if i is not None:
            clips.pop(i)
            refresh()

    def move(d):
        i = selected()
        if i is None or not 0 <= i + d < len(clips):
            return
        clips[i], clips[i + d] = clips[i + d], clips[i]
        refresh()
        tree.selection_set(str(i + d))

    def edit_kill(_=None):
        i = selected()
        if i is None:
            return
        v = simpledialog.askfloat("Kill", "Segundo da kill neste clipe:",
                                  initialvalue=clips[i]["kill"] or 0.0, minvalue=0.0,
                                  maxvalue=clips[i]["dur"], parent=root)
        if v is not None:
            clips[i]["kill"] = v
            refresh()

    def auto_detect():
        def work():
            try:
                for n, c in enumerate(clips):
                    if c["kill"] is None:
                        log(f"Detectando kill {n + 1}/{len(clips)}...")
                        c["kill"] = detect_kill(c["path"], c["dur"])
                root.after(0, refresh)
                log("Kills detectadas. Confira/ajuste (duplo clique) antes de renderizar.")
            except Exception as e:
                log(f"Erro: {e}")
        threading.Thread(target=work, daemon=True).start()

    tree.bind("<Double-1>", edit_kill)
    for txt, cmd in (("Adicionar clipes", add_clips), ("Remover", remove), ("Subir", lambda: move(-1)),
                     ("Descer", lambda: move(1)), ("Editar kill", edit_kill),
                     ("Detectar kills\n(automático)", auto_detect)):
        ttk.Button(btns, text=txt, command=cmd, width=16).pack(pady=3)

    opt = ttk.LabelFrame(root, text="3) Opções")
    opt.pack(fill="x", padx=10, pady=6)
    vars_ = {}

    def field(label, key, default, row, col, kind="entry", values=None):
        ttk.Label(opt, text=label).grid(row=row, column=col * 2, sticky="e", padx=4, pady=3)
        v = tk.StringVar(value=str(default))
        vars_[key] = v
        w = (ttk.Combobox(opt, textvariable=v, values=values, width=12, state="readonly")
             if kind == "combo" else ttk.Entry(opt, textvariable=v, width=8))
        w.grid(row=row, column=col * 2 + 1, sticky="w", padx=4, pady=3)

    field("Batidas por corte", "bpc", 4, 0, 0)
    field("Batidas antes da kill", "pre", 2, 0, 1)
    field("Início na música (s)", "mstart", 0, 0, 2)
    field("Transição (s, máx 10)", "trans", 0.3, 1, 0)
    field("Tipo de transição", "ttype", "fade", 1, 1, "combo", TRANSITIONS)
    field("Fade-in inicial (s)", "fin", 2, 1, 2)
    field("Fade-out final (s)", "fout", 2, 2, 0)
    field("Bitrate (Mbps)", "br", 80, 2, 1)
    field("Encoder", "enc", "x264", 2, 2, "combo", ["x264", "nvenc"])

    bottom = ttk.Frame(root)
    bottom.pack(fill="x", padx=10, pady=6)
    pb = ttk.Progressbar(bottom, maximum=1.0)
    pb.pack(fill="x", pady=4)
    ttk.Label(bottom, textvariable=info_var, wraplength=820).pack(anchor="w")
    go = ttk.Button(bottom, text="▶ Renderizar highlight (1080p60 · 80 Mbps)")
    go.pack(pady=6)

    def start_render():
        if not music_var.get() or not clips:
            return messagebox.showwarning("Faltam dados", "Escolha a música e adicione clipes.")
        if any(c["kill"] is None for c in clips):
            return messagebox.showwarning("Kills", "Alguns clipes estão sem kill. Use 'Detectar kills' "
                                                   "ou edite manualmente.")
        out = filedialog.asksaveasfilename(defaultextension=".mp4", filetypes=[("MP4", "*.mp4")],
                                           initialfile="highlight.mp4")
        if not out:
            return
        try:
            o = Options(int(vars_["bpc"].get()), int(vars_["pre"].get()), float(vars_["trans"].get()),
                        vars_["ttype"].get(), float(vars_["fin"].get()), float(vars_["fout"].get()),
                        int(vars_["br"].get()), vars_["enc"].get(), float(vars_["mstart"].get()))
        except ValueError:
            return messagebox.showerror("Opções", "Confira os números nas opções.")
        go.state(["disabled"])

        def work():
            try:
                render(music_var.get(), [(c["path"], c["kill"]) for c in clips], out, o,
                       progress=lambda f: root.after(0, lambda: pb.configure(value=f)), log=log)
                root.after(0, lambda: messagebox.showinfo("Pronto", f"Salvo em:\n{out}"))
            except Exception as e:
                root.after(0, lambda: messagebox.showerror("Erro", str(e)))
            finally:
                root.after(0, lambda: go.state(["!disabled"]))
        threading.Thread(target=work, daemon=True).start()

    go.configure(command=start_render)
    root.mainloop()


# ----------------------------------------------------------------------------
# Linha de comando
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Highlight FiveM sincronizado com a batida da música")
    ap.add_argument("--music")
    ap.add_argument("--clips", nargs="+", help="pasta(s) ou arquivos de vídeo, em ordem")
    ap.add_argument("--kills", help="JSON {\"arquivo.mp4\": segundo_da_kill}; o que faltar é detectado")
    ap.add_argument("-o", "--out", default="highlight.mp4")
    ap.add_argument("--bpc", type=int, default=4, help="batidas por corte")
    ap.add_argument("--pre", type=int, default=2, help="batidas antes da kill")
    ap.add_argument("--transition", type=float, default=0.3, help="segundos (0=corte seco, máx 10)")
    ap.add_argument("--ttype", default="fade", choices=TRANSITIONS)
    ap.add_argument("--fade-in", type=float, default=2.0)
    ap.add_argument("--fade-out", type=float, default=2.0)
    ap.add_argument("--bitrate", type=int, default=80, help="Mbps")
    ap.add_argument("--encoder", default="x264", choices=["x264", "nvenc"])
    ap.add_argument("--music-start", type=float, default=0.0)
    a = ap.parse_args()

    if not a.music or not a.clips:
        return run_gui()

    files = []
    for c in a.clips:
        p = Path(c)
        files += sorted(f for f in p.iterdir() if f.suffix.lower() in VIDEO_EXT) if p.is_dir() else [p]
    kills = json.load(open(a.kills, encoding="utf-8")) if a.kills else {}
    clips = []
    for f in files:
        k = kills.get(f.name)
        if k is None:
            k = detect_kill(f, media_duration(f))
            print(f"{f.name}: kill detectada em {k:.2f}s")
        clips.append((str(f), float(k)))
    o = Options(a.bpc, a.pre, a.transition, a.ttype, a.fade_in, a.fade_out, a.bitrate, a.encoder,
                a.music_start)
    render(a.music, clips, a.out, o, progress=lambda f: print(f"\r{f * 100:5.1f}%", end="", flush=True))
    print()


if __name__ == "__main__":
    main()
