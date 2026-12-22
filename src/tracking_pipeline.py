#!/usr/bin/env python3
"""Football tracking and tactical HUD prototype using hosted Roboflow inference."""
from __future__ import annotations
import argparse, os, time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import cv2
import numpy as np
import supervision as sv
from inference_sdk import InferenceHTTPClient
from tqdm import tqdm

PLAYER_MODEL = "football-players-detection-3zvbc/11"
PITCH_MODEL = "football-field-detection-f07vi/14"
API_URL = "https://detect.roboflow.com"

@dataclass
class Config:
    input_path: Path
    output_path: Path
    kit_mode: str = "dark_vs_white"
    pitch_every: int = 2
    vote_window: int = 30
    confidence: float = 0.30
    network_team: str | None = None
    max_retries: int = 4

class EMA:
    def __init__(self, alpha=0.22):
        self.alpha, self.value = alpha, None
    def update(self, value):
        self.value = value if self.value is None else self.alpha*value+(1-self.alpha)*self.value
        return self.value

def safe_infer(client, frame, model_id, retries=4):
    """Retry transient HTTP failures; propagate authentication and persistent errors."""
    for attempt in range(retries):
        try:
            result = client.infer(frame, model_id=model_id)
            if not isinstance(result, dict):
                raise TypeError("Inference response was not a dictionary")
            return result
        except Exception as exc:
            msg = str(exc).lower()
            transient = any(s in msg for s in ("520","502","503","504","500","timeout","temporarily unavailable"))
            if not transient or attempt == retries-1:
                raise
            time.sleep(min(2**attempt, 8))
    raise RuntimeError("Inference retry loop failed")

def predictions_to_detections(result: dict[str, Any], threshold: float) -> sv.Detections:
    boxes, scores, ids, names = [], [], [], {}
    for p in result.get("predictions", []):
        try:
            score=float(p.get("confidence",0))
            if score < threshold: continue
            x,y,w,h=(float(p[k]) for k in ("x","y","width","height"))
            cid=int(p.get("class_id",0))
            boxes.append([x-w/2,y-h/2,x+w/2,y+h/2]); scores.append(score); ids.append(cid)
            names[cid]=str(p.get("class",f"class_{cid}"))
        except (KeyError,TypeError,ValueError):
            continue
    if not boxes: return sv.Detections.empty()
    det=sv.Detections(xyxy=np.asarray(boxes,np.float32),
                      confidence=np.asarray(scores,np.float32),class_id=np.asarray(ids,int))
    det.data["class_name"]=np.asarray([names.get(i,str(i)) for i in ids])
    return det

def classify_kit_hsv(frame, box, mode):
    x1,y1,x2,y2=box.astype(int); h,w=frame.shape[:2]
    x1,x2=np.clip([x1,x2],0,w); y1,y2=np.clip([y1,y2],0,h)
    if x2<=x1 or y2<=y1: return "unknown"
    crop=frame[y1+int((y2-y1)*.12):y1+int((y2-y1)*.58),
               x1+int((x2-x1)*.18):x1+int((x2-x1)*.82)]
    if crop.size==0: return "unknown"
    hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV); hue,sat,val=cv2.split(hsv)
    valid=(sat>45)&(val>35)&~((hue>=32)&(hue<=90)&(sat>55))
    if np.count_nonzero(valid)<12: return "unknown"
    if mode=="red_vs_blue":
        red=np.count_nonzero(valid&((hue<=10)|(hue>=170)))
        blue=np.count_nonzero(valid&(hue>=95)&(hue<=135))
        return "red" if red>blue else "blue" if blue>red else "unknown"
    if mode=="dark_vs_white":
        return "dark" if float(np.median(val[valid]))<125 else "white"
    raise ValueError("Unsupported kit mode: "+mode)

class StableKitLabels:
    def __init__(self, window): self.history=defaultdict(lambda:deque(maxlen=window))
    def update(self, tracker_id, label):
        if label!="unknown": self.history[tracker_id].append(label)
        return Counter(self.history[tracker_id]).most_common(1)[0][0] if self.history[tracker_id] else "unknown"

def pitch_vertices():
    try:
        from sports.configs import SoccerPitchConfiguration
        return np.asarray(SoccerPitchConfiguration().vertices,np.float32)
    except Exception as exc:
        raise RuntimeError("Unable to load SoccerPitchConfiguration.vertices") from exc

def extract_keypoints(result):
    coords,scores=[],[]
    for p in result.get("predictions",[]):
        try:
            coords.append([float(p["x"]),float(p["y"])])
            scores.append(float(p.get("confidence",p.get("score",1))))
        except (KeyError,TypeError,ValueError): continue
    return np.asarray(coords,np.float32).reshape(-1,2),np.asarray(scores,np.float32)

def estimate_homography(result, vertices):
    image_pts,conf=extract_keypoints(result)
    n=min(len(image_pts),len(conf),len(vertices))
    if n<4: return None
    valid=conf[:n]>.35; src=image_pts[:n][valid]; dst=vertices[:n][valid]
    if len(src)<4: return None
    matrix,inliers=cv2.findHomography(src,dst,cv2.RANSAC,5.0)
    if matrix is None or inliers is None or int(inliers.sum())<4: return None
    return matrix

def project_point(matrix, point):
    p=cv2.perspectiveTransform(np.asarray([[point]],np.float32),matrix)[0,0]
    return p if np.isfinite(p).all() else None

def draw_ground_ellipse(frame, box, label):
    x1,y1,x2,y2=box.astype(int); centre=((x1+x2)//2,y2-3)
    axes=(max(10,(x2-x1)//2),max(4,(x2-x1)//7))
    colour=(40,70,235) if label in ("red","dark") else (235,145,45)
    layer=frame.copy(); cv2.ellipse(layer,centre,axes,0,0,360,colour,-1)
    cv2.addWeighted(layer,.32,frame,.68,0,frame); cv2.ellipse(frame,centre,axes,0,0,360,colour,2)

def draw_dashed_line(frame,p1,p2,colour,thickness=2,dash=9,gap=6):
    a,b=np.asarray(p1,float),np.asarray(p2,float); length=np.linalg.norm(b-a)
    if length<1:return
    direction=(b-a)/length
    for start in np.arange(0,length,dash+gap):
        q1=a+direction*start; q2=a+direction*min(start+dash,length)
        cv2.line(frame,tuple(q1.astype(int)),tuple(q2.astype(int)),colour,thickness,cv2.LINE_AA)

def draw_pill_label(frame,text,anchor):
    font,scale,thick=cv2.FONT_HERSHEY_SIMPLEX,.42,1
    (tw,th),_=cv2.getTextSize(text,font,scale,thick); x,y=anchor
    x=max(4,x-tw//2); y=max(th+8,y-8)
    cv2.rectangle(frame,(x-7,y-th-6),(x+tw+7,y+5),(25,29,38),-1)
    cv2.putText(frame,text,(x,y),font,scale,(235,240,245),thick,cv2.LINE_AA)

def draw_top_hud(frame,metrics,frame_no):
    h,w=frame.shape[:2]; layer=frame.copy(); cv2.rectangle(layer,(0,0),(w,66),(15,18,25),-1)
    cv2.addWeighted(layer,.88,frame,.12,0,frame)
    def fmt(k,u): return "--" if metrics.get(k) is None else f"{metrics[k]:.1f}{u}"
    for x,(title,value) in zip((22,w//3,w*2//3),
        (("LINE HEIGHT",fmt("line_height"," m")),("BACK-LINE WIDTH",fmt("line_width"," m")),("BALL SPEED",fmt("ball_speed"," km/h")))):
        cv2.putText(frame,title,(x,24),cv2.FONT_HERSHEY_SIMPLEX,.38,(155,165,180),1,cv2.LINE_AA)
        cv2.putText(frame,value,(x,49),cv2.FONT_HERSHEY_SIMPLEX,.62,(245,247,250),2,cv2.LINE_AA)
    cv2.putText(frame,f"FRAME {frame_no}",(max(10,w-130),48),cv2.FONT_HERSHEY_SIMPLEX,.42,(155,165,180),1,cv2.LINE_AA)

def run(cfg):
    key=os.getenv("ROBOFLOW_API_KEY")
    if not key: raise EnvironmentError("Set ROBOFLOW_API_KEY in the environment")
    if not cfg.input_path.exists(): raise FileNotFoundError(cfg.input_path)
    client=InferenceHTTPClient(api_url=API_URL,api_key=key)
    cap=cv2.VideoCapture(str(cfg.input_path))
    if not cap.isOpened(): raise RuntimeError(f"Cannot open {cfg.input_path}")
    fps=cap.get(cv2.CAP_PROP_FPS) or 25.0
    width,height=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cfg.output_path.parent.mkdir(parents=True,exist_ok=True)
    writer=cv2.VideoWriter(str(cfg.output_path),cv2.VideoWriter_fourcc(*"mp4v"),fps,(width,height))
    if not writer.isOpened(): cap.release(); raise RuntimeError("Cannot create output video")
    tracker=sv.ByteTrack(); labels=StableKitLabels(cfg.vote_window); vertices=pitch_vertices()
    transform=None; smooth={k:EMA() for k in ("line_height","line_width","ball_speed")}
    ball_prev=None; frame_no=0
    try:
        with tqdm(total=total or None,desc="Tracking frames") as bar:
            while True:
                ok,frame=cap.read()
                if not ok: break
                det=predictions_to_detections(safe_infer(client,frame,PLAYER_MODEL,cfg.max_retries),cfg.confidence)
                tracked=tracker.update_with_detections(det)
                if frame_no%cfg.pitch_every==0:
                    candidate=estimate_homography(safe_infer(client,frame,PITCH_MODEL,cfg.max_retries),vertices)
                    if candidate is not None: transform=candidate
                team_points=defaultdict(list)
                if tracked.tracker_id is not None:
                    for i,box in enumerate(tracked.xyxy):
                        tid=int(tracked.tracker_id[i]); team=labels.update(tid,classify_kit_hsv(frame,box,cfg.kit_mode))
                        draw_ground_ellipse(frame,box,team)
                        cv2.putText(frame,f"#{tid} {team}",(int(box[0]),max(14,int(box[1])-5)),
                                    cv2.FONT_HERSHEY_SIMPLEX,.42,(245,245,245),1,cv2.LINE_AA)
                        if transform is not None:
                            p=project_point(transform,((box[0]+box[2])/2,box[3]))
                            if p is not None: team_points[team].append(p)
                metrics={"line_height":None,"line_width":None,"ball_speed":None}
                team=cfg.network_team or ("red" if cfg.kit_mode=="red_vs_blue" else "dark")
                pts=team_points.get(team,[])
                if len(pts)>=2:
                    arr=np.asarray(pts); order=np.argsort(arr[:,1]); back=arr[order[:min(4,len(arr))]]
                    metrics["line_height"]=smooth["line_height"].update(float(np.mean(back[:,1])))
                    metrics["line_width"]=smooth["line_width"].update(float(np.ptp(back[:,0])))
                    # Draw short, dashed links between nearby projected defenders.
                    for i in range(len(back)):
                        for j in range(i+1,len(back)):
                            distance=float(np.linalg.norm(back[i]-back[j]))
                            if 3<=distance<=22:
                                p1=tuple(np.clip(back[i,:2],[0,0],[width-1,height-1]).astype(int))
                                p2=tuple(np.clip(back[j,:2],[0,0],[width-1,height-1]).astype(int))
                                draw_dashed_line(frame,p1,p2,(210,210,210))
                                draw_pill_label(frame,f"{distance:.1f}m",((p1[0]+p2[0])//2,(p1[1]+p2[1])//2))
                names=tracked.data.get("class_name",np.asarray([""]*len(tracked.xyxy)))
                ball_ids=[i for i,n in enumerate(names) if "ball" in str(n).lower()]
                if ball_ids:
                    i=ball_ids[0]; centre=np.asarray([(tracked.xyxy[i,0]+tracked.xyxy[i,2])/2,
                                                     (tracked.xyxy[i,1]+tracked.xyxy[i,3])/2],np.float32)
                    if ball_prev is not None:
                        old,old_frame=ball_prev; dt=max(1,frame_no-old_frame)/fps
                        speed=float(np.linalg.norm(centre-old)/dt*.036)
                        if .5<=speed<=34: metrics["ball_speed"]=smooth["ball_speed"].update(speed)
                    ball_prev=(centre,frame_no)
                draw_top_hud(frame,metrics,frame_no); writer.write(frame)
                frame_no+=1; bar.update(1)
    finally:
        cap.release(); writer.release()
    print(f"Saved output: {cfg.output_path}")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",required=True,type=Path); p.add_argument("--output",type=Path,default=Path("outputs/tracking_hud.mp4"))
    p.add_argument("--kit-mode",choices=("red_vs_blue","dark_vs_white"),default="dark_vs_white")
    p.add_argument("--pitch-every",type=int,default=2); p.add_argument("--vote-window",type=int,default=30)
    p.add_argument("--confidence",type=float,default=.30); p.add_argument("--network-team",default=None)
    a=p.parse_args()
    run(Config(a.input,a.output,a.kit_mode,max(1,a.pitch_every),max(1,a.vote_window),a.confidence,a.network_team))

if __name__=="__main__": main()
