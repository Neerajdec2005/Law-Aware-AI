# Law-Aware AI Web Interface

A modern, dynamic web interface for the Mars legal chatbot with Web3 integration.

## Features

- **Dynamic Chat Interface**: Real-time conversation with the Mars AI legal assistant
- **Web3 Integration**: Connect blockchain wallets and view network status
- **Modern UI**: Purple-black theme with smooth animations and responsive design
- **Legal Research**: Access to comprehensive legal databases and AI analysis
- **Statistics Dashboard**: Track conversation metrics and session information

## Tech Stack

- **Backend**: Flask (Python)
- **Frontend**: HTML5, CSS3, JavaScript (ES6+)
- **Web3**: Web3.js for blockchain integration
- **Styling**: Custom CSS with modern design principles
- **Icons**: Font Awesome 6

## Running the Web Interface

```bash
# Install dependencies
uv pip install -r requirements.txt

# Start the web server
python main.py web

# Or with custom options
python main.py web --host 127.0.0.1 --port 8000 --debug
```

The web interface will be available at `http://localhost:5000`

## Web3 Integration

The interface includes Web3 functionality:
- Automatic wallet detection (MetaMask, etc.)
- Network status display
- Blockchain connectivity indicators
- Future: Smart contract interactions for legal agreements

## API Endpoints

- `GET /` - Main chat interface
- `POST /api/chat` - Send chat messages
- `GET /api/history` - Get conversation statistics
- `POST /api/web3/connect` - Connect Web3 wallet
- `GET /api/web3/status` - Get Web3 connection status
- `GET /health` - Health check

## Development

The web interface is located in the `web/` directory:
- `web/app.py` - Flask application
- `web/templates/` - HTML templates
- `web/static/` - Static assets (CSS, JS, images)

## Browser Support

- Chrome 90+
- Firefox 88+
- Safari 14+
- Edge 90+

Web3 features require a Web3-compatible browser with wallet extensions.