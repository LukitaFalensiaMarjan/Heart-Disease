# Streamlit Cloud Deployment Guide

## Prerequisites

- GitHub account
- Streamlit account (free at streamlit.io)
- Project files on GitHub

## Step-by-Step Deployment

### 1. Prepare GitHub Repository

Push your project to GitHub:

```bash
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/health-assessment.git
git push -u origin main
```

### 2. Deploy to Streamlit Cloud

1. Go to [streamlit.io](https://streamlit.io)
2. Sign in with GitHub
3. Click "Create app" button
4. Select your repository containing this project
5. Select branch: `main`
6. Set main file path to: `app.py`
7. Click "Deploy"

### 3. Configuration (Optional)

Create `.streamlit/config.toml` in your project root:

```toml
[theme]
primaryColor = "#3b82f6"
backgroundColor = "#0f172a"
secondaryBackgroundColor = "#1e293b"
textColor = "#f1f5f9"
font = "sans serif"

[client]
showErrorDetails = false
toolbarMode = "minimal"

[server]
maxUploadSize = 200
enableXsrfProtection = true
```

### 4. Access Your Deployment

After deployment completes, your app will be live at:

```
https://health-assessment-YOUR_USERNAME.streamlit.app
```

## Troubleshooting

### Dependencies Not Installing

- Ensure `requirements.txt` is in the root directory
- Check package versions for compatibility

### Model Files Not Found

- Verify `saved_models/` folder exists with all `.pkl` files
- Commit model files to GitHub

### Performance Issues

- Streamlit Cloud has resource limits
- Consider optimizing model size if needed

## Updating Your Deployment

Changes to `main` branch automatically trigger redeployment:

```bash
git add .
git commit -m "Update dashboard"
git push origin main
```

The app will redeploy within a few minutes.

## Security Notes

- App runs in Streamlit's secure environment
- No data is logged or stored
- HTTPS is automatically enabled
- Consider adding authentication for production use

## Custom Domain

To use a custom domain:

1. Go to Streamlit app settings
2. Add custom domain
3. Update DNS records with provided CNAME

## Support

For deployment issues, visit:

- [Streamlit Community](https://discuss.streamlit.io)
- [Streamlit Documentation](https://docs.streamlit.io)
