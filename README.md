# 📄 AI Research Assistant for Academic Papers

An intelligent AI-powered chatbot that helps you understand academic papers through interactive Q&A sessions. Simply upload a PDF paper and ask questions about its content!

## 🎯 Features

- **📤 PDF Upload**: Upload academic papers in PDF format
- **💬 Interactive Q&A**: Ask natural language questions about your paper
- **📊 Configurable Parameters**:
  - **Explanation Level**: Beginner, Intermediate, or Expert
  - **Analysis Depth**: Quick Summary or Detailed Analysis
  - **Language Style**: Academic (fixed)
  - **Focus Area**: All aspects (methodology, findings, implications, limitations)
- **📝 Auto Summary**: Generate comprehensive paper summaries
- **📋 Paper Info**: View paper metadata and preview
- **🔄 Chat History**: Track all your questions and responses

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- Google Gemini API Key (get it from [Google AI Studio](https://makersuite.google.com/app/apikey))

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/ksmrdn/paper-reader-chatbot.git
   cd paper-reader-chatbot
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Setup environment variables**
   ```bash
   cp .env.example .env
   # Edit .env and add your GEMINI_API_KEY
   ```

5. **Run the application**
   ```bash
   streamlit run app.py
   ```

6. **Open in browser**
   Navigate to `http://localhost:8501`

## 📚 How to Use

1. **Upload a Paper**: Click on the file uploader in the sidebar and select your PDF paper
2. **Configure Parameters**: 
   - Select your preferred explanation level (Beginner/Intermediate/Expert)
   - Choose analysis depth (Quick Summary/Detailed Analysis)
3. **Ask Questions**: Type your question in the chat area and click "Ask Question"
4. **View Summary**: Go to the Summary tab to get an auto-generated paper summary
5. **Check Paper Info**: View paper metadata and preview in the Paper Info tab

## 🔧 Parameter Configuration

### Fixed Parameters
- **Language Style**: `academic` - Professional and clear explanations
- **Focus Area**: `all` - Covers methodology, findings, implications, and limitations

### Interactive Parameters (User Selectable)

**Explanation Level:**
- **Beginner**: Simple explanations with minimal jargon
- **Intermediate**: Balanced explanation with some technical terms
- **Expert**: In-depth analysis with technical details

**Analysis Depth:**
- **Quick Summary**: Brief overview in 2-3 sentences
- **Detailed Analysis**: Comprehensive analysis with examples

## 📁 Project Structure

```
paper-reader-chatbot/
├── app.py                 # Main Streamlit application
├── config.py              # Configuration and parameters
├── requirements.txt       # Python dependencies
├── .env.example          # Environment variables template
├── .gitignore            # Git ignore file
├── README.md             # This file
└── utils/
    ├── pdf_parser.py     # PDF extraction and parsing
    └── gemini_handler.py # Google Gemini API handler
```

## 🛠️ Technologies Used

- **Frontend**: Streamlit
- **LLM**: Google Gemini API
- **PDF Processing**: pdfplumber
- **Environment**: python-dotenv
- **Framework**: LangChain (for potential future enhancements)

## 📝 Example Use Cases

- Understanding research methodologies
- Extracting key findings from papers
- Learning about paper contributions
- Understanding limitations and future work
- Comparing similar papers

## 🎓 Example Questions You Can Ask

- "What is the main research question of this paper?"
- "Can you explain the methodology used?"
- "What are the key findings?"
- "What are the main contributions of this work?"
- "What are the limitations mentioned?"
- "How does this relate to previous work?"
- "What does this technical term mean?"

## ⚙️ Environment Variables

Create a `.env` file in the root directory:

```env
GEMINI_API_KEY=your_api_key_here
```

Get your Gemini API key from: https://makersuite.google.com/app/apikey

## 🚦 Getting Your Gemini API Key

1. Visit [Google AI Studio](https://makersuite.google.com/app/apikey)
2. Click "Get API Key"
3. Create a new API key
4. Copy and paste it into your `.env` file

## 📋 Current Limitations

- PDF text extraction accuracy depends on PDF quality
- Long papers may need to be split for better performance
- API rate limits apply based on your Gemini API plan
- Answers are based only on the paper content provided

## 🔮 Future Enhancements

- [ ] Multi-paper comparison
- [ ] Paper recommendation based on similarity
- [ ] Citation extraction and analysis
- [ ] Support for multiple languages
- [ ] Export chat history as PDF
- [ ] Integration with ArXiv API
- [ ] Fine-tuned models for specific domains
- [ ] Vector database for semantic search

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Report bugs
- Suggest new features
- Submit pull requests

## 📄 License

This project is open source and available under the MIT License.

## 💡 Tips for Best Results

1. **Use clear papers**: Well-structured PDFs work best
2. **Be specific**: Ask focused questions for better answers
3. **Adjust settings**: Try different explanation levels to find what works best
4. **Read summary first**: Start with the auto-generated summary to get context
5. **Follow up**: Ask follow-up questions for deeper understanding

## ❓ Troubleshooting

### API Key Error
- Make sure your `.env` file exists and contains your valid GEMINI_API_KEY

### PDF Upload Issues
- Ensure the PDF is not corrupted
- Try with a different PDF to test
- Check that the file size is reasonable

### Empty Responses
- Try rephrasing your question
- Change the explanation level
- Check that your PDF contains the information

## 📞 Support

For issues or questions:
1. Check the README thoroughly
2. Review error messages carefully
3. Try different parameters and settings
4. Check Google Gemini API status

---

**Made with ❤️ for students and researchers**
