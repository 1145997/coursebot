"""用通用文字合成跨分辨率页面，对比 dev.8 缩图流程与当前原像素流程。

python scripts/validate_ocr_adaptation.py --output logs/adaptation
不操作桌面、不连接课程、不调用 LLM。结果为合成样本关键字命中，不代表实机正确率。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from coursebot.ocr import TextOCR, compact_text


ANCHORS = ['章节测验','普通学习内容','题量','单选题','多选题','判断题','提交','下一节',
           '目录','计算机基础','数据存储','网络连接']


def render(width: int, height: int, font_size: int, foreground: int, font_path: str) -> np.ndarray:
    image=Image.new('RGB',(width,height),(245,245,245))
    draw=ImageDraw.Draw(image)
    font=ImageFont.truetype(font_path,font_size)
    title=ImageFont.truetype(font_path,font_size+8)
    x,y=round(width*.08),round(height*.12)
    draw.text((x,y),'章节测验：普通学习内容',font=title,fill=(foreground,)*3)
    y+=70
    rows=['题量：3','1【单选题】计算机基础知识有哪些？',
          'A、数据存储','B、网络连接','C、文字处理','D、以上内容',
          '2【多选题】请选择常用功能。','A、数据存储','B、网络连接',
          '3【判断题】这是一道普通测试题。','A、对','B、错','提交','下一节']
    for row in rows:
        draw.text((x,y),row,font=font,fill=(foreground,)*3)
        y+=max(font_size*2,34)
    draw.text((round(width*.8),round(height*.12)),'目录',font=font,fill=(foreground,)*3)
    for i in range(10):
        draw.text((round(width*.8),round(height*.2)+i*40),f'{i+1}. 普通学习内容',font=font,fill=(foreground,)*3)
    return cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2BGR)


def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',default='logs/adaptation')
    parser.add_argument('--font',default='C:/Windows/Fonts/msyh.ttc')
    parser.add_argument('--case',action='append')
    args=parser.parse_args()
    output=Path(args.output); output.mkdir(parents=True,exist_ok=True)
    ocr=TextOCR(); ocr.warmup()
    records=[]
    for name,w,h,size,gray in [('1080p',1920,1080,22,40),('2880-small-low-contrast',2880,1918,16,160),
                              ('4k-small',3840,2160,16,60),('1080p-tiny',1920,1080,12,145),
                              ('4k-micro-low-contrast',3840,2160,9,200)]:
        if args.case and name not in args.case:
            continue
        image=render(w,h,size,gray,args.font)
        cv2.imwrite(str(output/f'{name}.png'),image)
        scale=min(1,2400/w)
        old=cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA) if scale<1 else image
        start=time.perf_counter()
        with ocr._lock: raw,_=ocr._full(old)
        previous=[l for item in raw or [] if (l:=ocr._to_line(item,scale)) and l.score>=.5]
        old_seconds=time.perf_counter()-start
        start=time.perf_counter(); current=ocr.full(image)
        new_seconds=time.perf_counter()-start
        def hits(lines):
            text=compact_text(' '.join(l.text for l in lines))
            return [key for key in ANCHORS if compact_text(key) in text]
        old_hits,new_hits=hits(previous),hits(current)
        record=dict(case=name,size=[w,h],font_px=size,old_hits=len(old_hits),new_hits=len(new_hits),
            anchors=len(ANCHORS),old_seconds=round(old_seconds,3),new_seconds=round(new_seconds,3),
            old_missing=[a for a in ANCHORS if a not in old_hits],new_missing=[a for a in ANCHORS if a not in new_hits],
            diagnostics=dict(ocr.last_diagnostics))
        records.append(record)
        (output/f'{name}-ocr.txt').write_text('\n'.join(l.text for l in current),encoding='utf-8')
        print(json.dumps(record,ensure_ascii=False),flush=True)
    (output/'results.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__': main()
