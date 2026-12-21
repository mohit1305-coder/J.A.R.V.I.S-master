import pyttsx3
import speech_recognition as sr

engine = pyttsx3.init()
engine.say("Hello Mohit. JARVIS audio system is working.")
engine.runAndWait()

recognizer = sr.Recognizer()

with sr.Microphone() as source:
    print("Speak something...")
    recognizer.adjust_for_ambient_noise(source, duration=1)
    audio = recognizer.listen(source)

try:
    text = recognizer.recognize_google(audio, language="en-in")
    print("You said:", text)

except Exception as e:
    print("Audio recognition error:", e)
    