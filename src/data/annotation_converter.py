import json
from pathlib import Path

def coco_to_yolo(coco_json_path, output_dir, img_width, img_height):
    with open(coco_json_path) as f: coco = json.load(f)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    id2name = {i["id"]:i["file_name"] for i in coco["images"]}
    labels  = {i["file_name"]:[] for i in coco["images"]}
    for ann in coco["annotations"]:
        x,y,w,h = ann["bbox"]
        cx,cy,nw,nh = (x+w/2)/img_width,(y+h/2)/img_height,w/img_width,h/img_height
        labels[id2name[ann["image_id"]]].append(f"{ann['category_id']} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
    for fname, lines in labels.items():
        with open(Path(output_dir)/(Path(fname).stem+".txt"),"w") as f: f.write("\n".join(lines))
    print(f"Converted {len(labels)} images → {output_dir}")
