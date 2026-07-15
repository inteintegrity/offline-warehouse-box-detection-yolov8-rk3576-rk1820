import os
import sys


ROOT_DIR = os.path.dirname(
    os.path.abspath(__file__)
)


VENV_DIR = os.path.join(
    ROOT_DIR,
    "../rknn3_env"
)


PY_VER = f"python{sys.version_info.major}.{sys.version_info.minor}"


for site_packages in [

    os.path.join(
        VENV_DIR,
        "lib",
        PY_VER,
        "site-packages"
    ),

    os.path.join(
        VENV_DIR,
        "lib64",
        PY_VER,
        "site-packages"
    )

]:

    if os.path.isdir(site_packages):

        sys.path.insert(
            0,
            site_packages
        )



import cv2
import numpy as np


from rknn3lite.api.rknn3_lite import RKNN3Lite




# =====================
# model
# =====================


MODEL = "../model/best.rknn"

WEIGHT = "../model/best.weight"



# RKNN模型固定输入

INPUT_SIZE = 640



CONF = 0.05

NMS_THRESH = 0.45




class Detector:



    def __init__(self):


        print("Loading RK1820...")


        self.rknn = RKNN3Lite()



        ret = self.rknn.load_rknn(

            model_path=MODEL,

            weight_path=WEIGHT

        )


        if ret != 0:

            raise RuntimeError(
                "load rknn failed"
            )



        ret = self.rknn.init_runtime(

            target="rk1820",

            core_mask=0x01

        )



        if ret != 0:

            raise RuntimeError(
                "init runtime failed"
            )


        print("RK1820 ready")





    # =====================
    # preprocess
    # =====================


    def preprocess(
            self,
            img
    ):


        img = cv2.resize(

            img,

            (
                INPUT_SIZE,
                INPUT_SIZE
            )

        )


        img = cv2.cvtColor(

            img,

            cv2.COLOR_BGR2RGB

        )


        # RKNN要求:
        # [1,640,640,3]

        img = np.expand_dims(

            img,

            axis=0

        )


        return img.astype(
            np.uint8
        )






    # =====================
    # postprocess
    # =====================


    def postprocess(

            self,

            outputs,

            shape

    ):



        if outputs is None:

            print(
                "output is None"
            )

            return []



        output = np.asarray(

            outputs[0],

            dtype=np.float32

        )



        print(
            "raw output:",
            output.shape
        )



        output = np.squeeze(
            output
        )



        print(
            "squeeze output:",
            output.shape
        )



        # YOLOv8:
        # (6,8400)


        if output.shape[0] != 6:

            print(
                "unexpected output"
            )

            return []



        h,w = shape[:2]



        detections=[]



        num = output.shape[1]



        for i in range(num):


            x = output[0,i]

            y = output[1,i]

            bw = output[2,i]

            bh = output[3,i]


            conf = output[4,i]



            if conf < CONF:

                continue




            x1 = int(

                (x-bw/2)

                *

                w

                /

                INPUT_SIZE

            )



            y1 = int(

                (y-bh/2)

                *

                h

                /

                INPUT_SIZE

            )



            x2 = int(

                (x+bw/2)

                *

                w

                /

                INPUT_SIZE

            )



            y2 = int(

                (y+bh/2)

                *

                h

                /

                INPUT_SIZE

            )



            # 防止越界


            x1=max(
                0,
                x1
            )

            y1=max(
                0,
                y1
            )


            x2=min(
                w,
                x2
            )


            y2=min(
                h,
                y2
            )



            detections.append(

                {

                    "box":

                    [

                        x1,

                        y1,

                        x2,

                        y2

                    ],


                    "score":

                    float(conf),


                    "class_id":

                    0

                }

            )



        print(
            "before nms:",
            len(detections)
        )



        if len(detections)==0:

            return []



        boxes=[]

        scores=[]



        for d in detections:


            x1,y1,x2,y2=d["box"]


            boxes.append(

                [

                    x1,

                    y1,

                    x2-x1,

                    y2-y1

                ]

            )


            scores.append(
                d["score"]
            )




        keep = cv2.dnn.NMSBoxes(

            boxes,

            scores,

            CONF,

            NMS_THRESH

        )



        result=[]



        if len(keep)>0:


            for i in keep.flatten():


                result.append(
                    detections[i]
                )



        print(
            "after nms:",
            len(result)
        )



        return result






    # =====================
    # inference
    # =====================


    def detect(

            self,

            img

    ):


        input_tensor = self.preprocess(
            img
        )



        outputs = self.rknn.inference(

            inputs=[

                input_tensor

            ]

        )



        if outputs is None:


            print(
                "RKNN inference failed"
            )


            return []



        return self.postprocess(

            outputs,

            img.shape

        )