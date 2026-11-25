
# IMPORTING LIBRARIES
from flask import Flask, render_template, Response, request, redirect, send_file, session
from flask_sqlalchemy import SQLAlchemy
import pickle
import numpy as np
import cv2
import os
from datetime import datetime
import mediapipe as mp
import time
import time as t
from keras_facenet import FaceNet
from scipy.spatial.distance import cosine
from generate_embeddings import generate_embeddings
from collections import defaultdict

# import winsound
# LOCATION VERIFICATION MODULE

#  home Location 
home_LAT = 17.151011
home_LON = 81.641404
ALLOWED_RADIUS = 200   # meters

# # college Location 
# COLLEGE_LAT = 17.067498
# COLLEGE_LON = 81.873380
# ALLOWED_RADIUS = 200   # meters



correct_predictions = 0
total_predictions = 0

location_verified_flag = False

DISPLAY_HOLD_TIME = 2   # seconds

face_memory = {}


app = Flask(__name__)
app.secret_key = "attendance_secret"


camera = None
capture_camera = None          #capture feed
camera_running = False


# -----------------------------
# CAPTURE MODE VARIABLES
# -----------------------------
capture_name = None
capture_count = 0
capture_running = False


# recognition_counter = {}

current_subject = None   # ✅ ADD THIS 


# -----------------------------
# DATABASE CONFIG DATABASE MODULE
# -----------------------------

basedir = os.path.abspath(os.path.dirname(__file__))

app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///' + os.path.join(basedir, 'attendance.db')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)

# -----------------------------
#  CREATING DATABASE TABLES
# -----------------------------

class User(db.Model):

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100))
    password = db.Column(db.String(100))
    role = db.Column(db.String(20))
    department = db.Column(db.String(100))
    subject = db.Column(db.String(100))

class Student(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100))
    roll_no = db.Column(db.String(50), unique=True, nullable=False)
    department = db.Column(db.String(100))
    group = db.Column(db.String(100))

class Attendance(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    student_id = db.Column(db.Integer)
    date = db.Column(db.String(20))
    time = db.Column(db.String(20))
    subject = db.Column(db.String(100))

# -----------------------------
# CREATE DATABASE
# -----------------------------

with app.app_context():

    db.create_all()

    if User.query.filter_by(role="admin").first() is None:

        admin = User(
            username="admin",
            password="admin123",
            role="admin"
        )

        db.session.add(admin)
        db.session.commit()

    

# -----------------------------
# LOAD FACE EMBEDDINGS
# -----------------------------

def load_embeddings():
    if not os.path.exists("embeddings.pkl"):
        return [], []
    with open("embeddings.pkl", "rb") as f:
        data = pickle.load(f)
    return np.array(data["embeddings"]), data["labels"]

# LOADING FACENET MODEL

embedder = FaceNet()

# -----------------------------
# MEDIAPIPE FACE DETECTOR FACE DETECTION MODULE
# -----------------------------

mp_face_detection = mp.solutions.face_detection

face_detector = mp_face_detection.FaceDetection(
    model_selection=0,
    min_detection_confidence=0.6
)

# -----------------------------
# ROUTES
# -----------------------------

@app.route("/")
def welcome():
    return render_template("welcome.html")


@app.route("/login", methods=["GET","POST"])
def login():

    if request.method == "POST":

        username = request.form.get("username")
        password = request.form.get("password")

        user = User.query.filter_by(username=username, password=password).first()

        if user:

            session["role"] = user.role
            session["user"] = user.username
            session["subject"] = user.subject   

            global current_subject
            current_subject = user.subject   # ✅ STORE GLOBALLY

            if user.role == "admin":
                return redirect("/admin_dashboard")

            elif user.role == "faculty":
                return redirect("/faculty_dashboard")

        else:
            return render_template("login.html", error="Invalid Username or Password")

    return render_template("login.html")


@app.route("/admin_dashboard")
def admin_dashboard():



    # 🔐 RBAC CHECK
    if "role" not in session or session["role"] != "admin":
        return redirect("/login")
    



    # count students
    total_students = Student.query.count()

    # count faculty
    total_faculty = User.query.filter_by(role="faculty").count()

    # today's date
    today = datetime.now().strftime("%Y-%m-%d")

    # present today
    present_today = db.session.query(Attendance.student_id)\
        .filter_by(date=today)\
        .distinct()\
        .count()

    # absent today
    absent_today = total_students - present_today

    return render_template(
        "admin_dashboard.html",
        total_students=total_students,
        total_faculty=total_faculty,
        present_today=present_today,
        absent_today=absent_today
    )


from datetime import date



@app.route("/faculty_dashboard")
def faculty_dashboard():


    # 🔐 RBAC CHECK
    if "role" not in session or session["role"] != "faculty":
        return redirect("/login")
    


    # Total students
    total_students = Student.query.count()

    # Today's date
    today = date.today().isoformat()

    # Students present today (assuming your Attendance table has 'date' column)
    present_today = db.session.query(Attendance.student_id)\
        .filter_by(date=today, subject=session.get("subject"))\
        .distinct()\
        .count()

    # Absent students
    absent_today = total_students - present_today

    print(total_students, present_today, absent_today)  # ✅ Debugging print

    return render_template(
        "faculty_dashboard.html",
        total_students=total_students,
        present_today=present_today,
        absent_today=absent_today
    )




@app.route("/attendance")
def attendance_page():

    # 🔐 RBAC CHECK
    if "role" not in session or session["role"] != "faculty":
        return redirect("/login")
    

    return render_template("attendance_page.html")

# LOCATION VERIFICATION MODULE


from math import radians, cos, sin, asin, sqrt

@app.route("/verify_location", methods=["POST"])
def verify_location():

    user_lat = float(request.form.get("lat"))
    user_lon = float(request.form.get("lon"))
    # distance calculation
    def calculate_distance(lat1, lon1, lat2, lon2):
        R = 6371000  # meters
        dlat = radians(lat2 - lat1)
        dlon = radians(lon2 - lon1)
        a = sin(dlat/2)**2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon/2)**2
        c = 2 * asin(sqrt(a))
        return R * c
    distance = calculate_distance(user_lat, user_lon, home_LAT, home_LON)    
    global location_verified_flag
    if distance <= ALLOWED_RADIUS:
        location_verified_flag = True
        return "ALLOW"
    else:
        location_verified_flag = False
        return "DENY"







from datetime import date

@app.route("/analytics")
def analytics():

    if "role" not in session or session["role"] not in ["admin", "faculty"]:
        return redirect("/login")
    records = Attendance.query.all()
    total_students = Student.query.count()

    day_counts = {}

    unique_data = {}

    for r in records:
        key = (r.date, r.student_id)

        if key not in unique_data:
            unique_data[key] = True

            if r.date not in day_counts:
                day_counts[r.date] = 0

            day_counts[r.date] += 1

    labels = list(day_counts.keys())

    present_values = []
    absent_values = []

    for d in labels:
        present = day_counts[d]
        absent = total_students - present

        present_values.append(present)
        absent_values.append(absent)

    # Today stats
    today = date.today().isoformat()
    present_today = Attendance.query.filter_by(date=today).count()
    absent_today = total_students - present_today

    return render_template(
        "analytics.html",
        labels=labels,
        present_values=present_values,
        absent_values=absent_values,
        present=present_today,
        absent=absent_today
    )

    

# -----------------------------
# STUDENTS
# -----------------------------

@app.route("/students")
def students():

    # 🔐 RBAC CHECK
    if "role" not in session or session["role"] != "admin":
        return redirect("/login")

    all_students = Student.query.all()

    return render_template("students.html", students=all_students)

@app.route("/edit_student/<int:id>", methods=["GET","POST"])
def edit_student(id):

    if "role" not in session or session["role"] != "admin":
        return redirect("/login")

    student = Student.query.get(id)

    if request.method == "POST":
        student.name = request.form["name"]
        student.roll_no = request.form["roll_no"]
        student.department = request.form["department"]
        student.group = request.form["group"]

        db.session.commit()
        return redirect("/students")

    return render_template("edit_student.html", student=student)


@app.route("/faculty")
def faculty():

    # 🔐 RBAC CHECK
    if "role" not in session or session["role"] != "admin":
        return redirect("/login")

    all_faculty = User.query.filter_by(role="faculty").all()

    return render_template("faculty.html", faculty=all_faculty)

@app.route("/edit_faculty/<int:id>", methods=["GET","POST"])
def edit_faculty(id):

    if "role" not in session or session["role"] != "admin":
        return redirect("/login")

    faculty = User.query.get(id)

    if request.method == "POST":
        faculty.username = request.form["username"]
        faculty.password = request.form["password"]
        faculty.department = request.form["department"]
        faculty.subject = request.form["subject"]

        db.session.commit()
        return redirect("/faculty")

    return render_template("edit_faculty.html", faculty=faculty)



@app.route("/add_student", methods=["GET","POST"])
def add_student():

    # 🔐 RBAC CHECK
    if "role" not in session or session["role"] != "admin":
        return redirect("/login")
    
    if request.method == "POST":

        name = request.form["name"]

        roll_no = request.form["roll_no"]

        existing = Student.query.filter_by(roll_no=roll_no).first()

        # if existing:
        #     return "❌ Roll Number already exists!"

        if existing:
            return render_template(
                "add_student.html",
                error="Roll Number already exists!"
    )

        #  NEW
        department = request.form["department"]
        group = request.form["group"]

        new_student = Student(
            
            name=name,
            roll_no=roll_no,
            department=department,
            group=group
        )

        db.session.add(new_student)
        db.session.commit()

        return redirect(f"/capture_faces/{name}")

    return render_template("add_student.html")
   


@app.route("/add_faculty", methods=["GET","POST"])
def add_faculty():


    #  RBAC CHECK
    if "role" not in session or session["role"] != "admin":
        return redirect("/login")
    


    if request.method == "POST":

        username = request.form["username"]
        password = request.form["password"]

        #  NEW
        department = request.form["department"]
        subject = request.form["subject"]

        new_faculty = User(
            username=username,
            password=password,
            role="faculty",
            department=department,
            subject=subject
        )

        

        db.session.add(new_faculty)
        db.session.commit()

        return redirect("/admin_dashboard")

    return render_template("add_faculty.html")




# -----------------------------
# STOP CAMERA
# -----------------------------

@app.route("/stop_camera")
def stop_camera():

    global camera_running
    global camera
    global recognition_counter

    camera_running = False
    recognition_counter = {}

    if camera is not None:
        camera.release()
        camera = None

    return "Camera stopped"



# -----------------------------
# REPORTS
# -----------------------------

@app.route("/reports")
def reports():

    if "role" not in session or session["role"] not in ["admin"]:
        return redirect("/login")
    
    date = request.args.get("date")

    selected_subject = request.args.get("subject")
    selected_group = request.args.get("group")   # ✅ ADD

    query = Attendance.query

    #  ADD THIS BLOCK HERE
    if date:
        query = query.filter_by(date=date)

    if selected_subject:
        query = query.filter_by(subject=selected_subject)

    if selected_group:
        # filter using student table
        student_ids = [s.id for s in Student.query.filter_by(group=selected_group).all()]
        query = query.filter(Attendance.student_id.in_(student_ids))

    records = query.all()

    subjects = db.session.query(Attendance.subject).distinct().all()
    subjects = [s[0] for s in subjects if s[0]]

    groups = db.session.query(Student.group).distinct().all()
    groups = [g[0] for g in groups if g[0]]

    report_data = []

    for record in records:

        student = Student.query.get(record.student_id)
        if not student:
            continue

        report_data.append({
            
            "name": student.name,
            "roll_no": student.roll_no,
            "group": student.group,
            "date": record.date,
            "time": record.time,
            "subject": record.subject,
            "status": "Present"
        })

    return render_template(
        "reports.html",
        records=report_data,
        subjects=subjects,
        groups=groups,
        #role="admin" 
          role=session.get('role')  #  PASTE THIS LINE HERE

        
    )


@app.route("/attendance_reports")
def attendance_reports():

    if "role" not in session or session["role"] != "faculty":
        return redirect("/login")

    faculty_subject = session.get("subject")
    date = request.args.get("date")
    selected_group = request.args.get("group")

    #  BASE QUERY (faculty subject)
    query = Attendance.query.filter_by(subject=faculty_subject)

    # DATE FILTER
    if date:
        query = query.filter_by(date=date)

    #  GROUP FILTER
    if selected_group:
        student_ids = [s.id for s in Student.query.filter_by(group=selected_group).all()]
        query = query.filter(Attendance.student_id.in_(student_ids))

    records = query.all()

    report_data = []

    for record in records:

        student = Student.query.get(record.student_id)
        if not student:
            continue

        report_data.append({
            "name": student.name,
            "roll_no": student.roll_no,
            "group": student.group,
            "date": record.date,
            "time": record.time,
            "subject": record.subject,
            "status": "Present"
        })

    return render_template(
        "reports.html",
        records=report_data,
        role="faculty"
    )

# -----------------------------
# DOWNLOAD CSV
# -----------------------------


import csv
from io import StringIO

  #  ADD Response here


@app.route("/download_excel")
def download_excel():

    selected_date = request.args.get("date")
    selected_subject = request.args.get("subject")
    selected_group = request.args.get("group")

    #  FORCE SUBJECT FOR FACULTY
    if session.get("role") == "faculty":
        selected_subject = session.get("subject")

    query = Attendance.query

    #  DATE FILTER
    if selected_date:
        query = query.filter_by(date=selected_date)

    #  SUBJECT FILTER
    if selected_subject:
        query = query.filter_by(subject=selected_subject)

    #  GROUP FILTER (SAFE)
    if selected_group:
        student_ids = [s.id for s in Student.query.filter_by(group=selected_group).all()]
        
        if student_ids:   #  IMPORTANT CHECK
            query = query.filter(Attendance.student_id.in_(student_ids))

    records = query.all()

    # CREATE CSV
    output = StringIO()
    writer = csv.writer(output)

    writer.writerow(["Roll No", "Name", "Group", "Subject", "Date", "Time", "Status"])

    for record in records:

        student = Student.query.get(record.student_id)

        if not student:
            continue

        writer.writerow([
            student.roll_no,
            student.name,
            student.group,
            record.subject,
            str(record.date),
            str(record.time),
            "Present"
        ])

    output.seek(0)

    return Response(
        output,
        mimetype="text/csv",
        headers={
            "Content-Disposition": "attachment;filename=attendance.csv"
        }
    )


@app.route("/attendance_summary")
def attendance_summary():

    students = Student.query.all()
    records = Attendance.query.all()

    # Get total unique days
    total_days = len(set([r.date for r in records]))

    summary = []

    for student in students:

        present_days = db.session.query(Attendance.date)\
            .filter_by(student_id=student.id)\
            .distinct()\
            .count()

        percentage = 0
        if total_days > 0:
            percentage = (present_days / total_days) * 100

        summary.append({
            "name": student.name,
            "present": present_days,
            "total": total_days,
            "percentage": round(percentage, 2)
        })

    return render_template("summary.html", summary=summary)




# -----------------------------
# CAMERA STREAM
# -----------------------------

def generate_frames():

    global camera
    global camera_running
    global recognition_counter

    if camera is None:
       camera = cv2.VideoCapture(0)
    # if camera is None:
    #     camera = cv2.VideoCapture(1, cv2.CAP_DSHOW)

    # if not camera.isOpened():
    #     print("Phone camera could not be opened!")
    #     camera = None
    #     return

    camera_running = True
    frame_count = 0

    #  Load embeddings ONCE (important)
    known_embeddings, known_names = load_embeddings()

    

    while camera_running:

        success, frame = camera.read()
        if not success:
            break
        # IMAGE PREPROCESSING MODULE
        frame = cv2.resize(frame, (640,480))
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # FACE DETECTION MODULE
        results = face_detector.process(rgb)

        frame_count += 1

        if results.detections and len(known_embeddings) > 0:

            for detection in results.detections:

                bbox = detection.location_data.relative_bounding_box

                #convert to pixels

                h, w, _ = frame.shape

                x = int(bbox.xmin * w)
                y = int(bbox.ymin * h)
                width = int(bbox.width * w)
                height = int(bbox.height * h)

                x = max(0, x)
                y = max(0, y)

                #  Add padding (important)
                padding = 20
                x1 = max(0, x - padding)
                y1 = max(0, y - padding)
                x2 = min(w, x + width + padding)
                y2 = min(h, y + height + padding)
                # Face Cropping + Cleaning:
                face = rgb[y1:y2, x1:x2]

                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                face_id = None
                min_dist = 50   # threshold (tune if needed)

                for fid in face_memory:
                    old_cx, old_cy = face_memory[fid]["center"]

                    dist = ((cx - old_cx)**2 + (cy - old_cy)**2) ** 0.5

                    if dist < min_dist:
                        face_id = fid
                        break

                # If no match → create new face
                if face_id is None:
                    face_id = f"{cx}_{cy}"
                    face_memory[face_id] = {
                        "name": "Unknown",
                        "last_seen": 0,
                        "count": 0,
                        "center": (cx, cy)
                    }


                    face_memory[face_id]["center"] = (cx, cy)




                if face_id not in face_memory:
                    face_memory[face_id] = {
                        "name": "Unknown",
                        "last_seen": 0,
                        "count": 0
                    }

                name = "Unknown"

                if face.size > 0 and frame_count % 10 == 0:
                    # Face Cropping + Cleaning:
                    face_resized = cv2.resize(face, (160,160))
                    face_input = np.expand_dims(face_resized, axis=0)
                    # FACE RECOGNITION
                    embedding = embedder.embeddings(face_input)[0]

                    min_distance = float("inf")
                    identity = "Unknown"

                    for i, known_embedding in enumerate(known_embeddings):
                        # MATCHING MODULE
                        distance = cosine(embedding, known_embedding)

                        if distance < min_distance:
                            min_distance = distance
                            identity = known_names[i]

                    
                    # if min_distance<0.45
                    if min_distance < 0.40:   # slightly relaxed

                        name = identity

                        # global last_recognized_name, last_seen_time

                        face_memory[face_id]["name"] = name
                        face_memory[face_id]["last_seen"] = t.time()
                        face_memory[face_id]["count"] += 1

                        print(name, "count:", face_memory[face_id]["count"])

                        #  Confirm after stable recognition
                        # if face_memory[face_id]["count"] >= 3:
                        if face_memory[face_id]["count"] >= 4:    

                            global correct_predictions, total_predictions

                            total_predictions += 1

                            with app.app_context():   #  FIX HERE

                                #student = Student.query.filter_by(name=name).first()
                                if name.startswith("faculty_"):
                                    print("Faculty detected:", name)
                                else:
                                    student = Student.query.filter_by(name=name).first()

                                if student:
                                    correct_predictions += 1
                                    print(f" Correct Recognition: {name}")
                                else:
                                    print(f"❌ Wrong Recognition: {name}")

                                accuracy = (correct_predictions / total_predictions) * 100
                                print(f"🎯 Accuracy: {accuracy:.2f}%")

                                if student:
                                    if location_verified_flag:
                                        mark_attendance(student.id, current_subject)
                                    # winsound.Beep(1000, 300)   # frequency, duration
                                    face_memory[face_id]["marked"] = True
                                    face_memory[face_id]["mark_time"] = t.time()

                            face_memory[face_id]["count"] = 0
                        

                # If not recognized, use last known name for few seconds
                if name == "Unknown":
                    if t.time() - face_memory[face_id]["last_seen"] < DISPLAY_HOLD_TIME:
                        name = face_memory[face_id]["name"]

                #  Draw box + label
                cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)


                display_text = name

                if name != "Unknown" and not name.startswith("faculty_"):
                    with app.app_context():
                        student = Student.query.filter_by(name=name).first()
                        if student:
                            display_text = f"{name} ({student.roll_no})"

                cv2.putText(frame, display_text, (x1,y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
                
                # Show attendance marked message
                if "marked" in face_memory[face_id]:
                    if t.time() - face_memory[face_id]["mark_time"] < 2:
                        cv2.putText(frame, "Attendance Marked",
                                    (x1, y2 + 30),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.7, (0,255,0), 2)
                

        # -----------------------------
        # CLEANUP OLD FACES (PASTE HERE)
        # -----------------------------
        current_time = t.time()
        to_delete = []

        for fid in face_memory:
            if current_time - face_memory[fid]["last_seen"] > 3:
                to_delete.append(fid)

        for fid in to_delete:
            del face_memory[fid]

        #  Encode frame
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

        
        t.sleep(0.03)




 #capture feed IMAGE CAPTURE MODULE

def generate_capture_frames():

    global capture_camera, capture_name, capture_count, capture_running

    dataset_path = os.path.join("dataset", capture_name)

    if not os.path.exists(dataset_path):
        os.makedirs(dataset_path)

    # Load embeddings
    if os.path.exists("embeddings.pkl"):
        with open("embeddings.pkl", "rb") as f:
            data = pickle.load(f)
            known_embeddings = data["embeddings"]
            known_names = data["labels"]
    else:
        known_embeddings = []
        known_names = []

    if capture_camera is None:
       capture_camera = cv2.VideoCapture(0)

    # if capture_camera is None:
    #     capture_camera = cv2.VideoCapture(1, cv2.CAP_DSHOW)

    # if not capture_camera.isOpened():
    #     print("Phone camera could not be opened for face capture!")
    #     capture_camera = None
    #     return

    frame_skip = 0
    duplicate_detected = False
    duplicate_count = 0
    DUPLICATE_THRESHOLD = 3

    while capture_running:
        #  Reload embeddings dynamically
        if os.path.exists("embeddings.pkl"):
            with open("embeddings.pkl", "rb") as f:
                data = pickle.load(f)
                known_embeddings = data["embeddings"]

        success, frame = capture_camera.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = face_detector.process(rgb)

        if results.detections:

            for detection in results.detections:

                bbox = detection.location_data.relative_bounding_box

                h, w, _ = frame.shape

                x = int(bbox.xmin * w)
                y = int(bbox.ymin * h)
                width = int(bbox.width * w)
                height = int(bbox.height * h)

                padding = 20
                x1 = max(0, x - padding)
                y1 = max(0, y - padding)
                x2 = min(w, x + width + padding)
                y2 = min(h, y + height + padding)

                face = rgb[y1:y2, x1:x2]

                if face.size == 0:
                    continue

                frame_skip += 1
                if frame_skip % 5 != 0:
                    continue

                face_resized = cv2.resize(face, (160,160))
                face_input = np.expand_dims(face_resized, axis=0)

                # Generate embedding
                embedding = embedder.embeddings(face_input)[0]

                #  SINGLE DUPLICATE CHECK (STRONG)
                duplicate_found = False

                for known_embedding in known_embeddings:

                    distance = cosine(embedding, known_embedding)

                    if distance < 0.40:   # 🔥 BEST VALUE
                        duplicate_found = True
                        break

                #  IF DUPLICATE → DO NOT SAVE
                if duplicate_found:
                    cv2.putText(frame, "Already Registered!",
                                (50, 80),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.8,
                                (0,0,255), 2)
                    continue


                gray = cv2.cvtColor(face_resized, cv2.COLOR_RGB2GRAY)
                if cv2.Laplacian(gray, cv2.CV_64F).var() < 100:
                    continue

                # SAVE IMAGE
                face_bgr = cv2.cvtColor(face_resized, cv2.COLOR_RGB2BGR)

                file_path = os.path.join(dataset_path, f"{capture_count}.jpg")
                cv2.imwrite(file_path, face_bgr)

                capture_count += 1
                print(f"Saved {capture_count}")

                if capture_count >= 20:
                    capture_running = False
                    break

        # Draw count
        cv2.putText(frame, f"Captured: {capture_count}/20",
                    (20,30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0,255,0), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

        t.sleep(0.03)

    capture_camera.release()
    capture_camera = None

    # AFTER CAPTURE COMPLETE

    #  Generate embeddings after capture completes
    generate_embeddings()
    print("✅ Embeddings updated automatically")

    return
        



@app.route("/stop_capture")
def stop_capture():
    global capture_running, capture_camera

    capture_running = False

    if capture_camera is not None:
        capture_camera.release()
        capture_camera = None

    return "stopped"

#capture feed ends IMAGE CAPTURE MODULE


@app.route('/video_feed')
def video_feed():

    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


#capture feed IMAGE CAPTURE MODULE
@app.route('/capture_video_feed')
def capture_video_feed():
    return Response(
        generate_capture_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )
#capture feed ends


@app.route("/my_attendance")
def my_attendance():

    attendance_records = Attendance.query.all()

    report_data = []

    for record in attendance_records:

        student = Student.query.get(record.student_id)

        report_data.append({
            "name": student.name,
            "date": record.date,
            "time": record.time
        })

    return render_template("my_attendance.html", records=report_data)







import pickle

#capture feed 
@app.route("/capture_faces/<name>")
def capture_faces(name):

    global capture_name, capture_count, capture_running

    capture_name = name
    capture_count = 0
    capture_running = True

    return render_template("capture_faces.html", name=name,page="student")


@app.route("/capture_faculty/<username>")
def capture_faculty(username):

    global capture_name, capture_count, capture_running

    capture_name = "faculty_" + username   # 🔥 IMPORTANT (avoid conflict)
    capture_count = 0
    capture_running = True

    return render_template("capture_faces.html", name=username,page="faculty")

#capture feed ends



import shutil

@app.route("/delete_student/<int:id>")
def delete_student(id):


    #  RBAC CHECK
    if "role" not in session or session["role"] != "admin":
        return redirect("/login")

    student = Student.query.get(id)

    if student:

        # delete dataset folder
        dataset_path = os.path.join("dataset", student.name)

        if os.path.exists(dataset_path):
            shutil.rmtree(dataset_path)

        #  DELETE ATTENDANCE RECORDS
        Attendance.query.filter_by(student_id=id).delete()

        # delete student
        db.session.delete(student)
        db.session.commit()

        # regenerate embeddings
        generate_embeddings()

    return redirect("/students")


@app.route("/delete_faculty/<int:id>")
def delete_faculty(id):

    faculty = User.query.get(id)

    if faculty:
        dataset_path = os.path.join("dataset", "faculty_" + faculty.username)

        if os.path.exists(dataset_path):
            shutil.rmtree(dataset_path)

        db.session.delete(faculty)
        db.session.commit()

        generate_embeddings()

    return redirect("/faculty")

# -----------------------------
# MARK ATTENDANCE
# -----------------------------



def mark_attendance(student_id, subject):
    

    today = datetime.now().strftime("%Y-%m-%d")
    now_time = datetime.now().strftime("%H:%M:%S")

    # Get faculty subject from session
    existing = Attendance.query.filter_by(
        student_id=student_id,
        date=today,
        subject=subject   #  IMPORTANT
    ).first()

    if not existing:
        new_record = Attendance(
            student_id=student_id,
            date=today,
            time=now_time,
            subject=subject   #  SAVE SUBJECT
        )

        db.session.add(new_record)
        db.session.commit()

        print("Attendance marked for subject:", subject)




@app.route("/logout")
def logout():

    session.clear()

    return redirect("/")

# -----------------------------
# RUN APP
# -----------------------------

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)