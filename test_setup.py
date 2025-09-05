"""
Test Setup Script
================

This script tests the spam email classifier setup to ensure everything is working correctly.

Author: AI Assistant
Date: 2025
"""

import os
import sys
import importlib.util

def test_imports():
    """Test if all required packages can be imported"""
    print("🧪 Testing package imports...")
    
    required_packages = [
        'pandas', 'numpy', 'sklearn', 'nltk', 'streamlit', 
        'matplotlib', 'seaborn', 'plotly', 'wordcloud'
    ]
    
    failed_imports = []
    
    for package in required_packages:
        try:
            if package == 'sklearn':
                import sklearn
            elif package == 'nltk':
                import nltk
            elif package == 'streamlit':
                import streamlit
            elif package == 'matplotlib':
                import matplotlib
            elif package == 'seaborn':
                import seaborn
            elif package == 'plotly':
                import plotly
            elif package == 'wordcloud':
                import wordcloud
            else:
                __import__(package)
            print(f"  ✅ {package}")
        except ImportError as e:
            print(f"  ❌ {package}: {e}")
            failed_imports.append(package)
    
    if failed_imports:
        print(f"\n⚠️  Failed to import: {', '.join(failed_imports)}")
        print("💡 Run: pip install -r requirements.txt")
        return False
    else:
        print("\n✅ All packages imported successfully!")
        return True

def test_files():
    """Test if all required files exist"""
    print("\n📁 Testing file structure...")
    
    required_files = [
        'app.py',
        'spam_classifier.py',
        'requirements.txt',
        'README.md',
        'data/sample_emails.csv',
        'notebooks/spam_classifier_analysis.ipynb'
    ]
    
    missing_files = []
    
    for file_path in required_files:
        if os.path.exists(file_path):
            print(f"  ✅ {file_path}")
        else:
            print(f"  ❌ {file_path}")
            missing_files.append(file_path)
    
    if missing_files:
        print(f"\n⚠️  Missing files: {', '.join(missing_files)}")
        return False
    else:
        print("\n✅ All required files present!")
        return True

def test_data():
    """Test if the sample data is valid"""
    print("\n📊 Testing sample data...")
    
    try:
        import pandas as pd
        df = pd.read_csv('data/sample_emails.csv')
        
        # Check basic structure
        if 'label' not in df.columns or 'subject' not in df.columns or 'body' not in df.columns:
            print("  ❌ Missing required columns")
            return False
        
        # Check data types
        if df['label'].dtype != 'object':
            print("  ❌ Label column should be text")
            return False
        
        # Check for missing values
        if df.isnull().any().any():
            print("  ❌ Found missing values in data")
            return False
        
        # Check label distribution
        label_counts = df['label'].value_counts()
        if 'spam' not in label_counts.index or 'ham' not in label_counts.index:
            print("  ❌ Missing spam or ham labels")
            return False
        
        print(f"  ✅ Dataset shape: {df.shape}")
        print(f"  ✅ Spam emails: {label_counts.get('spam', 0)}")
        print(f"  ✅ Ham emails: {label_counts.get('ham', 0)}")
        print("  ✅ Data validation passed!")
        return True
        
    except Exception as e:
        print(f"  ❌ Error reading data: {e}")
        return False

def test_classifier():
    """Test if the classifier can be imported and initialized"""
    print("\n🤖 Testing classifier...")
    
    try:
        from spam_classifier import SpamClassifier
        
        # Initialize classifier
        classifier = SpamClassifier()
        print("  ✅ SpamClassifier imported and initialized")
        
        # Test preprocessing
        test_text = "This is a test email for classification."
        processed = classifier.preprocess_text(test_text)
        print(f"  ✅ Text preprocessing works: '{processed[:30]}...'")
        
        return True
        
    except Exception as e:
        print(f"  ❌ Error testing classifier: {e}")
        return False

def test_streamlit_app():
    """Test if the Streamlit app can be imported"""
    print("\n🌐 Testing Streamlit app...")
    
    try:
        # Try to import the app module
        spec = importlib.util.spec_from_file_location("app", "app.py")
        app_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(app_module)
        
        print("  ✅ Streamlit app imports successfully")
        return True
        
    except Exception as e:
        print(f"  ❌ Error importing Streamlit app: {e}")
        return False

def main():
    """Main test function"""
    print("🧪 Spam Email Classifier - Setup Test")
    print("=" * 50)
    
    # Check if we're in the right directory
    if not os.path.exists('app.py') or not os.path.exists('spam_classifier.py'):
        print("❌ Please run this script from the spam-email-classifier directory")
        return
    
    tests = [
        ("Package Imports", test_imports),
        ("File Structure", test_files),
        ("Sample Data", test_data),
        ("Classifier", test_classifier),
        ("Streamlit App", test_streamlit_app)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n🔍 Running {test_name} test...")
        result = test_func()
        results.append((test_name, result))
    
    # Summary
    print("\n" + "=" * 50)
    print("📋 TEST SUMMARY")
    print("=" * 50)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name}: {status}")
        if result:
            passed += 1
    
    print(f"\n🎯 Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! Your setup is ready.")
        print("\n🚀 Next steps:")
        print("   1. Run: streamlit run app.py")
        print("   2. Run: python spam_classifier.py")
        print("   3. Open notebooks/spam_classifier_analysis.ipynb")
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Please fix the issues above.")
        print("\n💡 Common solutions:")
        print("   - Run: pip install -r requirements.txt")
        print("   - Check file paths and structure")
        print("   - Ensure all files are in the correct directories")

if __name__ == "__main__":
    main()