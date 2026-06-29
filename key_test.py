import cv2
import numpy as np

img = np.zeros((200, 500, 3), dtype='uint8')
cv2.namedWindow("Key Test — press arrow keys  Q=quit")
cv2.imshow("Key Test — press arrow keys  Q=quit", img)

print("Press arrow keys:")
while True:
    raw = cv2.waitKey(0)   # wait forever — catches all keys
    key = raw & 0xFF
    if key == ord('q'): break
    print(f"  raw={raw}  key={key}  hex_raw={hex(raw)}")
    img[:] = 0
    cv2.putText(img, f"raw={raw}  key={key}",
                (20,80), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,255,0), 2)
    cv2.putText(img, f"hex={hex(raw)}",
                (20,120), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,200,255), 2)
    cv2.imshow("Key Test — press arrow keys  Q=quit", img)

cv2.destroyAllWindows()