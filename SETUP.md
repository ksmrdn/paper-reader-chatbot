# 🚀 Setup Guide - Paper Reader Chatbot

## Step-by-Step Setup Instructions

### Step 1: Get Your Gemini API Key

1. Go to [Google AI Studio](https://makersuite.google.com/app/apikey)
2. Sign in with your Google account
3. Click **"Get API Key"** button
4. Click **"Create API Key in new project"**
5. Copy the generated API key
6. Keep this key safe - don't share it!

### Step 2: Clone or Download the Repository

```bash
# If you have git installed
git clone https://github.com/ksmrdn/paper-reader-chatbot.git
cd paper-reader-chatbot

# Or download as ZIP and extract
```

### Step 3: Setup Python Environment

```bash
# Check Python version (should be 3.8 or higher)
python --version

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Linux/Mac:
source venv/bin/activate

# On Windows:
venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
# Upgrade pip
pip install --upgrade pip

# Install all required packages
pip install -r requirements.txt
```

### Step 5: Configure Environment Variables

```bash
# Copy the example file
cp .env.example .env

# Open .env file and add your Gemini API Key
# .env file should look like:
# GEMINI_API_KEY=your_actual_api_key_here
```

### Step 6: Run the Application

```bash
# Make sure virtual environment is still activated
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

---

## ✅ Verification Checklist

Before using the chatbot, verify:

- [ ] Python 3.8+ is installed
- [ ] Virtual environment is created
- [ ] All dependencies installed (`pip list` shows streamlit, google-generativeai, etc.)
- [ ] `.env` file exists with valid `GEMINI_API_KEY`
- [ ] Streamlit runs without errors
- [ ] Browser opens to `http://localhost:8501`
- [ ] Sidebar shows "Upload your PDF paper" section

---

## 🔧 Troubleshooting Setup

### Issue: "Python not found"
**Solution:**
- Install Python from [python.org](https://www.python.org)
- Add Python to system PATH
- Restart terminal/command prompt

### Issue: "pip: command not found"
**Solution:**
- Ensure Python is installed correctly
- Try: `python -m pip --version`
- Update pip: `python -m pip install --upgrade pip`

### Issue: "streamlit: command not found"
**Solution:**
```bash
# Make sure virtual environment is activated
# Then reinstall:
pip install streamlit
```

### Issue: "GEMINI_API_KEY not found"
**Solution:**
- Check `.env` file exists in project root
- Verify the key format: `GEMINI_API_KEY=your_key_here` (no quotes)
- Restart the app: `streamlit run app.py`

### Issue: "ModuleNotFoundError"
**Solution:**
```bash
# Ensure virtual environment is activated
# Reinstall all dependencies
pip install -r requirements.txt --force-reinstall
```

---

## 📱 First Time Usage

1. **Start the app**: `streamlit run app.py`
2. **Upload a sample paper**: Use any PDF research paper
3. **Set parameters**: 
   - Try "Beginner" level first
   - Try "Quick Summary" depth first
4. **Ask a simple question**: "What is this paper about?"
5. **Generate summary**: Click "Generate Summary" tab
6. **Explore**: Try different parameters and questions

---

## 🌐 Internet Connection

The app requires internet connection for:
- Google Gemini API calls
- Downloading dependencies (first time only)

---

## 🎯 Next Steps After Setup

1. Read the main [README.md](README.md)
2. Check out [example use cases](README.md#-example-use-cases)
3. Try different explanation levels
4. Experiment with different papers
5. Customize parameters as needed

---

## 📞 Getting Help

If you encounter issues:

1. Check this troubleshooting guide
2. Review error messages in terminal
3. Check `.env` file configuration
4. Verify API key validity
5. Restart the application

---

**You're all set! 🎉 Start asking questions about your papers!**
