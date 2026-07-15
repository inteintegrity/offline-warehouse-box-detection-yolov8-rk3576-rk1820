from fastapi import FastAPI,UploadFile
from fastapi.responses import FileResponse

import cv2
import numpy as np


from detector import Detector



app=FastAPI()


detector=Detector()



@app.get("/")
def index():

    return FileResponse(
        "../web/webui.html"
    )



@app.post("/detect")
async def detect(
    file:UploadFile
):


    data=await file.read()


    img=cv2.imdecode(
        np.frombuffer(
            data,
            np.uint8
        ),
        1
    )


    dets=detector.detect(
        img
    )


    for d in dets:

        x1,y1,x2,y2=d["box"]


        cv2.rectangle(
            img,
            (x1,y1),
            (x2,y2),
            (0,255,0),
            2
        )


    cv2.imwrite(
        "../result/result.jpg",
        img
    )


    return {

        "count":
        len(dets),

        "objects":
        dets
    }



@app.get("/result")
def result():

    return FileResponse(
        "../result/result.jpg"
    )