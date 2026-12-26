
import streamlit as st
import cv2
import numpy as np
import easyocr
from PIL import Image
import re

# --------------------------------
# تنظیمات اولیه برنامه
# --------------------------------

st.set_page_config(
    page_title="سیستم هوشمند پلاک خوان",
    page_icon="",
    layout="wide"
)

st.title(" سیستم هوشمند تشخیص پلاک خودرو")
st.write(
    "این برنامه با استفاده از پردازش تصویر و OCR "
    "محدوده پلاک خودرو را پیدا کرده و متن آن را استخراج می‌کند."
)

# --------------------------------
# بارگذاری مدل OCR
# --------------------------------

@st.cache_resource
def load_reader():
    return easyocr.Reader(['en'], gpu=False)

# --------------------------------
# تبدیل تصویر به فرمت OpenCV
# --------------------------------

def prepare_image(uploaded_file):

    image = Image.open(uploaded_file).convert("RGB")

    image = np.array(image)

    image = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2BGR
    )

    return image

# --------------------------------
# پیدا کردن محدوده احتمالی پلاک
# --------------------------------

def detect_plate(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # کاهش نویز
    blur = cv2.bilateralFilter(
        gray, 11, 17, 17
    )

    # استخراج لبه‌ها
    edges = cv2.Canny(
        blur, 30, 200
    )

    # پیدا کردن کانتور
    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_TREE,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # مرتب‌سازی کانتورها بر اساس مساحت
    contours = sorted(
        contours,
        key=cv2.contourArea,
        reverse=True
    )

    height, width = gray.shape

    candidates = []

    for contour in contours[:100]:

        area = cv2.contourArea(contour)

        if area < 500:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        if h == 0:
            continue

        ratio = w / h

        # نسبت ابعاد معمول پلاک مستطیلی
        if 2.0 <= ratio <= 6.0:

            # حذف محدوده‌های خیلی کوچک یا خیلی بزرگ
            if w > width * 0.08 and h > height * 0.015:

                candidates.append(
                    (x, y, w, h, area)
                )

    if not candidates:
        return None

    # انتخاب بزرگ‌ترین محدوده واجد شرایط
    candidates.sort(
        key=lambda item: item[4],
        reverse=True
    )

    x, y, w, h, _ = candidates[0]

    # کمی حاشیه برای جلوگیری از برش نوشته‌ها
    margin = 5

    x1 = max(0, x - margin)
    y1 = max(0, y - margin)

    x2 = min(width, x + w + margin)
    y2 = min(height, y + h + margin)

    plate = image[y1:y2, x1:x2]

    return plate, (x1, y1, x2, y2)

# --------------------------------
# آماده سازی تصویر پلاک
# --------------------------------

def preprocess_plate(plate):

    gray = cv2.cvtColor(
        plate,
        cv2.COLOR_BGR2GRAY
    )

    # بزرگ کردن تصویر
    gray = cv2.resize(
        gray,
        None,
        fx=2,
        fy=2,
        interpolation=cv2.INTER_CUBIC
    )

    # افزایش وضوح و کاهش نویز
    gray = cv2.GaussianBlur(
        gray, (3, 3), 0
    )

    # آستانه گذاری
    processed = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )[1]

    return processed

# --------------------------------
# خواندن متن پلاک با OCR
# --------------------------------

def read_plate(reader, plate):

    processed = preprocess_plate(plate)

    results = reader.readtext(
        processed,
        detail=1,
        paragraph=False,
        allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    )

    detected_text = []

    for result in results:

        text = result[1]

        confidence = result[2]

        if confidence > 0.15:

            detected_text.append(text)

    final_text = " ".join(detected_text)

    return final_text, processed

# --------------------------------
# اجرای برنامه
# --------------------------------

uploaded_file = st.file_uploader(
    "تصویر خودرو را انتخاب کنید",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = prepare_image(uploaded_file)

    st.subheader("تصویر ورودی")

    st.image(
        cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        ),
        use_container_width=True
    )

    if st.button(" شروع تشخیص پلاک"):

        with st.spinner("در حال پردازش تصویر..."):

            try:

                reader = load_reader()

                detection = detect_plate(image)

                if detection is None:

                    st.warning(
                        "محدوده مناسبی برای پلاک پیدا نشد. "
                        "لطفاً تصویر واضح‌تری انتخاب کنید."
                    )

                else:

                    plate, coordinates = detection

                    # نمایش پلاک روی تصویر اصلی
                    output = image.copy()

                    x1, y1, x2, y2 = coordinates

                    cv2.rectangle(
                        output,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        3
                    )

                    # خواندن پلاک
                    text, processed = read_plate(
                        reader,
                        plate
                    )

                    st.success("پردازش تصویر انجام شد!")

                    col1, col2 = st.columns(2)

                    with col1:

                        st.subheader(
                            "پلاک شناسایی شده"
                        )

                        st.image(
                            cv2.cvtColor(
                                plate,
                                cv2.COLOR_BGR2RGB
                            ),
                            use_container_width=True
                        )

                    with col2:

                        st.subheader(
                            "تصویر پردازش شده"
                        )

                        st.image(
                            processed,
                            use_container_width=True
                        )

                    st.subheader(
                        "نتیجه تشخیص"
                    )

                    st.image(
                        cv2.cvtColor(
                            output,
                            cv2.COLOR_BGR2RGB
                        ),
                        use_container_width=True
                    )

                    if text.strip():

                        st.success(
                            f"متن استخراج شده: {text}"
                        )

                    else:

                        st.warning(
                            "متنی از پلاک استخراج نشد."
                        )

                    # دانلود تصویر نتیجه
                    success, encoded = cv2.imencode(
                        ".jpg",
                        output
                    )

                    if success:

                        st.download_button(
                            label="دانلود تصویر نتیجه",
                            data=encoded.tobytes(),
                            file_name="plate_result.jpg",
                            mime="image/jpeg"
                        )

            except Exception as error:

                st.error(
                    f"خطا در اجرای برنامه: {error}"
                )

else:

    st.info(
        "برای شروع، یک تصویر خودرو بارگذاری کنید."
    )

st.divider()

st.caption(
    "پروژه آموزشی تشخیص پلاک خودرو | Python + OpenCV + EasyOCR"
)
