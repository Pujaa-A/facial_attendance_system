
AI POWERED FACIAL AUTHENTICATION AND ATTENDANCE MANAGEMENT SYSTEM 

a.Overview :

The Ai powered facial authentication and attendance management system is a Flask-based web application designed to automate attendance management using facial recognition and GPS-based location validation. The system captures facial images, generates embeddings using FaceNet, verifies the user's location using the Haversine Formula, and automatically records attendance in a SQLite database.

The project eliminates manual attendance procedures, reduces proxy attendance, and provides real-time attendance analytics and report generation.

b.Features :

1.Authentication Module
Admin Login
Faculty Login
Session Management
Role-Based Access Control (RBAC)

2.Student Management
Add Student
Edit Student Details
Delete Student
View Student Records

3.Faculty Management
Add Faculty
Edit Faculty Details
Delete Faculty
Subject Assignment

4.Face Registration Module
Capture Student Face Images
Capture Faculty Face Images
Automatic Dataset Creation
Automatic Embedding Generation

5.Face Detection Module
Real-Time Face Detection using MediaPipe
Face Cropping
Face Preprocessing

6.Face Recognition Module
FaceNet Embedding Extraction
Cosine Similarity Matching
Duplicate Face Prevention
Stable Face Verification

7.Location Verification Module
GPS Location Validation
Haversine Distance Calculation
Attendance Restricted to Authorized Area

8.Attendance Module
Automatic Attendance Marking
Subject-Wise Attendance Tracking
Duplicate Attendance Prevention

9.Reports Module
Date-wise Reports
Subject-wise Reports
Group-wise Reports
CSV Export

10.Analytics Module
Present Student Statistics`	
Absent Student Statistics
Attendance Visualization Dashboard

c.Technologies Used:

1.Frontend
HTML5
CSS3
Bootstrap
JavaScript

2.Backend
Python 3.x
Flask
Database
SQLite


3.Computer Vision & Machine Learning
OpenCV
MediaPipe
FaceNet
TensorFlow
Keras
NumPy
SciPy

4.Data Processing
CSV
Pickle

d.Required Python Packages

Install all required packages using:
pip install -r requirements.txt

e.Database Design:

1.User Table

Field	        Type	Description
id	              Integer	Primary Key
username       String	Login Username
password	       String	Login Password
role	               String	Admin / Faculty
department    String	Department Name
subject	       String	Assigned Subject

2.Student Table

Field		Type	Description
id	       		Integer	Primary Key
name      		String	Student Name
roll_no    		String	Roll Number
department	String	Department
group		String	Group

3.Attendance Table

Field		Type	Description
id			Integer	Primary Key
student_id	Integer	Student Reference ID
date			String	Attendance Date
time			String	Attendance Time
subject		String	Subject Name

f.System Workflow:

Admin Login
      │
      ▼
Add Students
      │
      ▼
Capture Face Images
      │
      ▼
Generate Face Embeddings
      │
      ▼
Faculty Login
      │
      ▼
Location Verification
      │
      ▼
Camera Initialization
      │
      ▼
Face Detection (MediaPipe)
      │
      ▼
Face Preprocessing
      │
      ▼
Face Embedding Extraction (FaceNet)
      │
      ▼
Face Matching (Cosine Similarity)
      │
      ▼
Attendance Marking
      │
      ▼
Database Storage
      │
      ▼
Reports and Analytics

g.Project Structure:

AI-Face-Recognition-Attendance-System/
│
├── app.py
├── attendance.db
├── embeddings.pkl
├── generate_embeddings.py
├── requirements.txt
│
├── dataset/
│   ├── Student1/
│   ├── Student2/
│   └── faculty_username/
│
├── static/
│   ├── css/
│   ├── js/
│   └── images/
│
├── templates/
│   ├── welcome.html
│   ├── login.html
│   ├── admin_dashboard.html
│   ├── faculty_dashboard.html
│   ├── attendance_page.html
│   ├── reports.html
│   ├── analytics.html
│   └── ...
│
└── attendance.db

h.Location Verification:

The system uses the Haversine Formula to calculate the distance between the user's current location and the predefined college location.

Sample Authorized Location
Latitude  : 17.1510111
Longitude : 81.632404
Radius    : 200 meters
Attendance is marked only if the user is within the allowed radius.

i.How to Run the Project:

Step 1: Create Virtual Environment
            python -m venv venv
Step 2: Activate Virtual Environment
	    Windows- venv\Scripts\activate
Step 3: Install Dependencies
	    pip install -r requirements.txt
Step 4: Run the Application
	    python app.py
Step 5: Open Browser
	     http://127.0.0.1:5000

Default Admin Credentials
Username : admin
Password : admin123
The admin account is automatically created when the application runs for the first time.

j.Attendance Recognition Process:

1.User logs in as Faculty.
2.Location is verified using GPS coordinates.
3.Camera starts capturing live video.
4.MediaPipe detects faces.
5.FaceNet generates facial embeddings.
6.Cosine similarity compares embeddings with registered users.
7.Recognized student is validated.
8.Attendance is marked automatically.
9.Attendance is stored in SQLite database.
10.Reports and analytics are updated.

k.Future Enhancements:

1.Face Anti-Spoofing Detection
2.Mobile Application Support
3.Cloud Database Integration
4.Multi-Camera Support
5.Email Notifications.
