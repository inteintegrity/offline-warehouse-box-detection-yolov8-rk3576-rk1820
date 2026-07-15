import os
import uuid

import cv2
import numpy as np

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from detector import Detector


# =========================
# 基础路径
# =========================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

print("BASE_DIR:")
print(BASE_DIR)


app = FastAPI()


# =========================
# RK1820 Detector
# =========================

detector = Detector()



# =========================
# 静态目录
# =========================

STATIC_DIR = os.path.join(
    BASE_DIR,
    "static"
)


RESULT_DIR = os.path.join(
    STATIC_DIR,
    "result"
)


os.makedirs(
    RESULT_DIR,
    exist_ok=True
)


print("static dir:")
print(STATIC_DIR)


print("result dir:")
print(RESULT_DIR)



app.mount(
    "/static",
    StaticFiles(
        directory=STATIC_DIR
    ),
    name="static"
)



# =========================
# 首页
# =========================


@app.get(
    "/",
    response_class=HTMLResponse
)
async def index():


    return """

<!DOCTYPE html>

<html>

<head>

<meta charset="utf-8">

<title>
RK1820 Warehouse Detection
</title>


<style>

body{

    font-family:Arial;

    margin:40px;

}


button{

    font-size:18px;

    padding:10px 20px;

}


img{

    margin-top:20px;

    max-width:900px;

}


#result{

    font-size:24px;

    margin-top:20px;

}


</style>


</head>


<body>


<h1>
RK3576 + RK1820 YOLO Warehouse Detection
</h1>


<input 
type="file"
id="file"
accept="image/*"
>


<button onclick="detect()">
开始检测
</button>


<div id="result">

</div>


<img 
id="result_img"
>



<script>


async function detect(){


    let file = 
    document.getElementById(
        "file"
    ).files[0];


    if(!file){

        alert(
            "请选择图片"
        );

        return;

    }



    let form =
    new FormData();



    form.append(
        "file",
        file
    );



    document.getElementById(
        "result"
    ).innerHTML =
    "检测中...";



    let response =
    await fetch(
        "/detect",
        {

            method:"POST",

            body:form

        }
    );



    let data =
    await response.json();



    if(data.error){


        document.getElementById(
            "result"
        ).innerHTML =
        data.error;


        return;

    }



    document.getElementById(
        "result"
    ).innerHTML =

    "检测数量: "

    +

    data.count;



    document.getElementById(
        "result_img"
    ).src =

    data.image

    +

    "?t="

    +

    Date.now();



}



</script>


</body>


</html>

"""




# =========================
# 图片检测接口
# =========================


@app.post(
    "/detect"
)
async def detect(
    file: UploadFile = File(...)
):


    try:


        data = await file.read()



        img = cv2.imdecode(

            np.frombuffer(
                data,
                dtype=np.uint8
            ),

            cv2.IMREAD_COLOR

        )



        if img is None:


            return JSONResponse(

                {
                    "error":
                    "image decode failed"
                }

            )



        # RK1820 推理

        detections = detector.detect(
            img
        )



        count = len(
            detections
        )



        # 绘制结果

        for d in detections:


            x1,y1,x2,y2 = d["box"]


            score = d["score"]



            cv2.rectangle(

                img,

                (x1,y1),

                (x2,y2),

                (0,255,0),

                2

            )



            cv2.putText(

                img,

                f"box:{score:.2f}",

                (

                    x1,

                    max(
                        y1-10,
                        20
                    )

                ),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.7,

                (0,255,0),

                2

            )



        filename = (

            str(uuid.uuid4())

            +

            ".jpg"

        )



        save_path = os.path.join(

            RESULT_DIR,

            filename

        )



        cv2.imwrite(

            save_path,

            img

        )



        return {


            "count":

            count,


            "image":

            "/static/result/"

            +

            filename,


            "objects":

            detections

        }




    except Exception as e:


        print(
            "detect error:",
            e
        )


        return JSONResponse(

            {

                "error":

                str(e)

            }

        )