# Contributing to Telecom Churn Predictor

Thank you for your interest in contributing! This document provides guidelines and instructions for contributing to this project.

---

## 📖 Code of Conduct

We are committed to providing a welcoming and inclusive environment for all contributors. Please:
- Be respectful and constructive
- Provide helpful feedback
- Focus on the code, not the coder
- Help others learn and grow

---

## 🐛 Found a Bug?

If you discover a bug, please help us by submitting a detailed issue:

1. **Check existing issues** to avoid duplicates
2. **Provide steps to reproduce:**
   - What you did
   - What you expected to happen
   - What actually happened
3. **Include environment details:**
   - Python version
   - OS (Windows/macOS/Linux)
   - Relevant dependencies and versions
4. **Add screenshots:** If applicable, attach images or error messages

---

## ✨ Have a Feature Idea?

We love feature suggestions! To propose a feature:

1. **Search existing discussions** to see if it's already been mentioned
2. **Create a GitHub issue** with the title "[FEATURE REQUEST]"
3. **Describe the feature:**
   - What problem does it solve?
   - How should it work?
   - Why is it important?
4. **Provide example use cases**

---

## 🚀 Pull Request Process

### Before You Start

1. **Fork the repository** on GitHub
2. **Clone your fork:**
   ```bash
   git clone https://github.com/YOUR-USERNAME/telecom-churn-predictor.git
   cd telecom-churn-predictor
   ```

3. **Create a feature branch:**
   ```bash
   git checkout -b feature/descriptive-branch-name
   ```
   
   Examples:
   - `feature/improve-model-accuracy`
   - `fix/streamlit-ui-bug`
   - `docs/update-readme`
   - `refactor/optimize-preprocessing`

### Making Changes

1. **Follow the project structure:**
   - ML code → `src/`
   - Web app → `app/`
   - Data → `data/`
   - Documentation → root directory

2. **Code style guidelines:**
   - Use PEP 8 style guide for Python
   - Add docstrings to functions and classes
   - Use meaningful variable names
   - Add comments for complex logic

3. **Example function:**
   ```python
   def load_and_clean_data(filepath: str) -> pd.DataFrame:
       """
       Load raw data from CSV and apply preprocessing transformations.
       
       Args:
           filepath: Path to the raw data CSV file
           
       Returns:
           Cleaned and preprocessed DataFrame
           
       Raises:
           FileNotFoundError: If the file doesn't exist
       """
       df = pd.read_csv(filepath)
       # ... cleaning logic
       return df
   ```

4. **Test your changes:**
   - Run the training pipeline if you modified ML code
   - Test the web app if you modified the UI
   - Verify all dependencies are correct

5. **Update documentation:**
   - Update README.md if behavior changed
   - Add docstrings for new functions
   - Update requirements.txt if you added dependencies

### Submitting Your PR

1. **Push your branch:**
   ```bash
   git add .
   git commit -m "Descriptive commit message"
   git push origin feature/descriptive-branch-name
   ```

2. **Open a Pull Request (PR):**
   - Go to GitHub and open a PR against `main`
   - Use a clear, descriptive title
   - Reference related issues (e.g., "Closes #123")
   - Provide a detailed description of your changes

3. **PR Description Template:**
   ```
   ## Description
   Brief description of what this PR does
   
   ## Type of Change
   - [ ] Bug fix
   - [ ] New feature
   - [ ] Documentation update
   - [ ] Refactoring
   
   ## Testing
   How to test these changes:
   1. Step one
   2. Step two
   
   ## Checklist
   - [ ] Code follows style guidelines
   - [ ] Added/updated docstrings
   - [ ] Updated README.md if needed
   - [ ] Tested locally
   - [ ] No new warnings/errors
   ```

4. **Code Review:**
   - Be open to feedback
   - Respond to review comments
   - Make requested changes
   - Push updates to the same branch

5. **Merging:**
   - Once approved, your PR will be merged
   - Your contribution will be acknowledged

---

## 🎯 Types of Contributions

### Bug Fixes
- **File name:** `fix/fix-short-description`
- **Example:** `fix/correct-feature-scaling-bug`

### New Features
- **File name:** `feature/feature-short-description`
- **Example:** `feature/add-batch-prediction`
- **Must include:** Documentation and tests

### Documentation
- **File name:** `docs/doc-update-description`
- **Example:** `docs/improve-getting-started-guide`

### Performance Improvements
- **File name:** `perf/performance-improvement`
- **Example:** `perf/optimize-model-inference`

### Refactoring
- **File name:** `refactor/refactoring-description`
- **Example:** `refactor/reorganize-preprocessing-pipeline`

---

## 📝 Commit Message Guidelines

Write clear, descriptive commit messages:

```
[TYPE] Short summary (50 chars max)

Detailed explanation of what changed and why.
Keep lines to 72 characters.

- Bullet point 1
- Bullet point 2
- Related issue: #123
```

**Types:** `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`

**Examples:**
```
feat: Add batch prediction functionality to web app

fix: Correct data scaling in preprocessing pipeline

docs: Update README with new usage examples

refactor: Simplify feature engineering logic
```

---

## 🧪 Testing Your Changes

### Test the Web Application
```bash
streamlit run app/app.py
# Test all pages and prediction functionality
```

### Test the ML Pipeline
```bash
cd src
python train_model.py
python evaluate_model.py
# Verify models are trained correctly
```

### Test Data Processing
```python
from src.data_preprocessing import load_data, clean_data

df = load_data('../data/raw/telco_churn.csv')
clean = clean_data(df)
print(clean.shape)  # Should output (7043, 30)
```

---

## 📚 Documentation Standards

### Python Docstrings
```python
def predict_churn(customer_data: pd.DataFrame, model_path: str) -> float:
    """
    Predict churn probability for a customer.
    
    This function loads a pre-trained model and makes churn predictions
    for the given customer data. Features are automatically scaled.
    
    Args:
        customer_data: DataFrame containing customer features
        model_path: Path to the trained model pickle file
        
    Returns:
        Churn probability (0.0 to 1.0)
        
    Raises:
        FileNotFoundError: If model file doesn't exist
        ValueError: If customer_data has missing required features
        
    Examples:
        >>> data = pd.DataFrame({'tenure': [12], 'charges': [50]})
        >>> prob = predict_churn(data, 'models/model.pkl')
        >>> print(f"{prob:.2%}")  # 0.43
    """
```

### Markdown Formatting
- Use headers for organization
- Use code blocks for examples
- Include badges for status
- Add table of contents for long docs

---

## 🔄 Development Workflow

### 1. Set Up Environment
```bash
python -m venv venv
# Activate virtual environment
pip install -r requirements.txt
```

### 2. Create Feature Branch
```bash
git checkout -b feature/your-feature
```

### 3. Make Changes
- Edit files
- Test thoroughly
- Update documentation

### 4. Commit & Push
```bash
git add .
git commit -m "Descriptive message"
git push origin feature/your-feature
```

### 5. Create Pull Request
- On GitHub, open PR against `main`
- Write clear description
- Reference related issues

### 6. Code Review
- Respond to feedback
- Make requested changes
- Update PR

### 7. Merge
- Once approved, PR is merged
- Delete your branch

---

## ⚠️ What We Cannot Accept

- Code violating the project license
- Code without proper documentation
- Commits with secrets/credentials
- Large binary files
- Code not following style guidelines
- PRs without clear descriptions

---

## 🏆 Recognition

Contributors are valued! We acknowledge contributions through:
- Listing in README.md
- GitHub commit history
- Public thanks in discussions
- Recognition in releases

---

## 📞 Questions or Need Help?

- **GitHub Issues:** For bugs and feature requests
- **GitHub Discussions:** For questions and ideas
- **Email:** Contact the maintainer
- **Documentation:** Check README.md and GETTING_STARTED.md

---

## 📋 Checklist Before Submitting PR

- [ ] Forked the repository
- [ ] Created feature branch with descriptive name
- [ ] Made changes following code style
- [ ] Added/updated docstrings
- [ ] Updated README.md if needed
- [ ] Updated requirements.txt if dependencies changed
- [ ] Tested changes locally
- [ ] Committed with clear messages
- [ ] Pushed to your fork
- [ ] Opened PR with detailed description
- [ ] Responded to review feedback

---

## 🎉 Thank You!

Your contributions make this project better for everyone. We truly appreciate your effort and enthusiasm!

Happy Contributing! 🚀
