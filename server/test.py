import cv2

from detector import Detector



IMAGE="../examples/test.jpg"


OUT="../result/test_result.jpg"



detector=Detector()



img=cv2.imread(
    IMAGE
)


print(
    "image:",
    IMAGE
)


print(
    "shape:",
    img.shape
)



detections=detector.detect(
    img
)



print(
    "count:",
    len(detections)
)



for d in detections:


    x1,y1,x2,y2=d["box"]

    score=d["score"]



    cv2.rectangle(
        img,
        (
            x1,
            y1
        ),
        (
            x2,
            y2
        ),
        (
            0,
            255,
            0
        ),
        2
    )



    label=f"box:{score:.2f}"



    cv2.putText(
        img,
        label,
        (
            x1,
            max(
                20,
                y1-10
            )
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (
            0,
            255,
            0
        ),
        2
    )



cv2.imwrite(
    OUT,
    img
)


print(
    "saved:",
    OUT
)