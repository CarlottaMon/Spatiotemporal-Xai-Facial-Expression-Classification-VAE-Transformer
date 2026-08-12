#!/usr/bin/env python3
import os
from pathlib import Path

# Konfiguration - erst definieren!
base_dir = "/data/monath/frames_raw"
frame_file = "frame_000002.jpg"

def find_all_frontal_folders(base_dir):
    """Findet ALLE frontal-Ordner mit frame_000002.jpg drin."""
    base_path = Path(base_dir)
    target_frame = frame_file
    results = []
    
    print(f"🔍 Suche in: {base_path.absolute()}")
    
    # 1. Prüfe ob Basis-Ordner existiert
    if not base_path.exists():
        print(f"❌ {base_dir} existiert nicht!")
        print("Versuche alternativen Pfad...")
        alt_path = Path("/home/monath/ma-carlotta-monath/data/frames_raw")
        if alt_path.exists():
            base_path = alt_path
            print(f"✅ Nutze: {base_path.absolute()}")
        else:
            return results
    
    # 2. Suche nach frame_000002.jpg in frontal-Ordnern
    print("Suche frontal-Ordner...")
    for frontal_path in base_path.rglob("frontal"):
        frame_path = frontal_path / target_frame
        if frame_path.exists():
            video_dir = frontal_path.parent
            subject = video_dir.parent
            results.append({
                'frontal': frontal_path,
                'video': video_dir,
                'subject': subject
            })
    
    # 3. Debug: Zeige SUB000004 Struktur
    aft_path = base_path / "SUB000004"
    print(f"\n📁 SUB000004-Check:")
    if aft_path.exists():
        print(f"  ✅ SUB000004/ existiert")
        for item in sorted(aft_path.iterdir()):
            if item.is_dir():
                frontal_sub = item / "frontal"
                frame_count = len(list(frontal_sub.glob("frame_*.jpg"))) if frontal_sub.exists() else 0
                print(f"  📁 {item.name}/frontal/ → {frame_count} Frames")
    else:
        print(f"  ❌ SUB000004/ nicht gefunden")
        print(f"  Verfügbare Subjects: {list(base_path.iterdir())[:5]}")
    
    # 4. Finde ALLE frame_000002.jpg (ohne frontal)
    print(f"\n🔍 ALLE {frame_file}:")
    all_frames = list(base_path.rglob(frame_file))
    for frame_path in all_frames[:5]:  # Erste 5
        rel_path = frame_path.relative_to(base_path)
        print(f"  📸 {rel_path}")
    
    return results

# Hauptprogramm
print("🚀 Starte Suche...")
frontal_list = find_all_frontal_folders(base_dir)

if frontal_list:
    print(f"\n✅ GEFUNDEN: {len(frontal_list)} frontal-Ordner")
    for info in frontal_list:
        print(f"  {info['subject'].name}/{info['video'].name}/frontal/")
else:
    print("\n❌ Keine passenden frontal-Ordner gefunden.")
