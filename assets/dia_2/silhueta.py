import cv2

# Load an image (reads in BGR color format by default)
img = cv2.imread("luffy.png")

# Convert to grayscale
blurred_image = cv2.GaussianBlur(img, (9, 9), 0)

# ret, thresh = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

# t_lower = 50
# t_upper = 150
# edge = cv2.Canny(gray, t_lower, t_upper)

# Display the result in a window
cv2.imshow("Grayscale Image", blurred_image)
cv2.waitKey(0)  # Wait indefinitely for a key press
cv2.destroyAllWindows()

# Save the modified image
cv2.imwrite("photo_gray.jpg", blurred_image)
