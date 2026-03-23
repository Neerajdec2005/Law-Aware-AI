"""
Law-Aware AI Web Application

Flask-based web interface with Web3 integration for the Mars legal chatbot.
"""

import logging
from flask import Flask, render_template, request, jsonify, session
from flask_cors import CORS
import json
import os
from datetime import datetime
from pathlib import Path
import sys
import uuid

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from config.settings import settings
from agent.legal_agent import MarsChatbot
from web3 import Web3
from web3.middleware.proof_of_authority import ExtraDataToPOAMiddleware

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__,
            template_folder=str(Path(__file__).parent / "templates"),
            static_folder=str(Path(__file__).parent / "static"))
app.secret_key = os.environ.get('FLASK_SECRET_KEY', 'law-aware-ai-secret-key-2024')
CORS(app)

# Initialize Web3
w3 = Web3(Web3.HTTPProvider('https://mainnet.infura.io/v3/YOUR_INFURA_PROJECT_ID'))
w3.middleware_onion.inject(ExtraDataToPOAMiddleware, layer=0)

# Global storage for chats (in production, use a database)
chats = {}

def get_or_create_chat(chat_id):
    """Get or create a chat instance."""
    if chat_id not in chats:
        chats[chat_id] = {
            'id': chat_id,
            'title': 'New Chat',
            'created_at': datetime.now(),
            'messages': [],
            'chatbot': MarsChatbot()
        }
    return chats[chat_id]

@app.route('/')
def index():
    """Main page with chat interface."""
    return render_template('index.html')

@app.route('/api/chats', methods=['GET'])
def get_chats():
    """Get all chats."""
    try:
        chat_list = []
        for chat_id, chat_data in chats.items():
            # Get first user message as title if available
            title = chat_data['title']
            if chat_data['messages']:
                for msg in chat_data['messages']:
                    if msg['role'] == 'user':
                        title = msg['content'][:50] + ('...' if len(msg['content']) > 50 else '')
                        break
            
            chat_list.append({
                'id': chat_id,
                'title': title,
                'created_at': chat_data['created_at'].isoformat(),
                'message_count': len(chat_data['messages'])
            })
        
        # Sort by creation time, newest first
        chat_list.sort(key=lambda x: x['created_at'], reverse=True)
        
        return jsonify(chat_list)
    except Exception as e:
        logger.error(f"Get chats error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/chats', methods=['POST'])
def create_chat():
    """Create a new chat."""
    try:
        chat_id = str(uuid.uuid4())
        chat = get_or_create_chat(chat_id)
        return jsonify({
            'id': chat_id,
            'title': chat['title'],
            'created_at': chat['created_at'].isoformat()
        })
    except Exception as e:
        logger.error(f"Create chat error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/chats/<chat_id>', methods=['GET'])
def get_chat(chat_id):
    """Get messages for a specific chat."""
    try:
        chat = get_or_create_chat(chat_id)
        return jsonify({
            'id': chat_id,
            'title': chat['title'],
            'messages': chat['messages'],
            'created_at': chat['created_at'].isoformat()
        })
    except Exception as e:
        logger.error(f"Get chat error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/chats/<chat_id>/messages', methods=['POST'])
def send_message(chat_id):
    """Send a message to a specific chat."""
    try:
        data = request.get_json()
        user_message = data.get('message', '').strip()

        if not user_message:
            return jsonify({'error': 'Empty message'}), 400

        chat = get_or_create_chat(chat_id)
        chatbot = chat['chatbot']

        # Process message
        response = chatbot.process_query(user_message)

        # Add messages to chat history
        timestamp = datetime.now().isoformat()
        chat['messages'].append({
            'role': 'user',
            'content': user_message,
            'timestamp': timestamp
        })
        chat['messages'].append({
            'role': 'assistant',
            'content': response,
            'timestamp': timestamp
        })

        # Get Web3 info if connected
        web3_info = {}
        if w3.is_connected():
            web3_info = {
                'connected': True,
                'block_number': w3.eth.block_number,
                'gas_price': str(w3.eth.gas_price)
            }
        else:
            web3_info = {'connected': False}

        return jsonify({
            'response': response,
            'timestamp': timestamp,
            'web3': web3_info
        })

    except Exception as e:
        logger.error(f"Chat error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/chats/<chat_id>', methods=['DELETE'])
def delete_chat(chat_id):
    """Delete a chat."""
    try:
        if chat_id in chats:
            del chats[chat_id]
        return jsonify({'success': True})
    except Exception as e:
        logger.error(f"Delete chat error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/chat', methods=['POST'])
def chat():
    """Handle chat messages (legacy endpoint for backward compatibility)."""
    try:
        data = request.get_json()
        user_message = data.get('message', '').strip()
        chat_id = data.get('chat_id', 'default')

        if not user_message:
            return jsonify({'error': 'Empty message'}), 400

        chat = get_or_create_chat(chat_id)
        chatbot = chat['chatbot']

        # Process message
        response = chatbot.process_query(user_message)

        # Add messages to chat history
        timestamp = datetime.now().isoformat()
        chat['messages'].append({
            'role': 'user',
            'content': user_message,
            'timestamp': timestamp
        })
        chat['messages'].append({
            'role': 'assistant',
            'content': response,
            'timestamp': timestamp
        })

        # Get Web3 info if connected
        web3_info = {}
        if w3.is_connected():
            web3_info = {
                'connected': True,
                'block_number': w3.eth.block_number,
                'gas_price': str(w3.eth.gas_price)
            }
        else:
            web3_info = {'connected': False}

        return jsonify({
            'response': response,
            'timestamp': datetime.now().isoformat(),
            'web3': web3_info
        })

    except Exception as e:
        logger.error(f"Chat error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/history', methods=['GET'])
def get_history():
    """Get chat history (legacy endpoint for backward compatibility)."""
    try:
        # Return list of chats for backward compatibility
        chat_list = []
        for chat_id, chat_data in chats.items():
            chat_list.append({
                'id': chat_id,
                'title': chat_data['title'],
                'created_at': chat_data['created_at'].isoformat(),
                'message_count': len(chat_data['messages'])
            })
        
        return jsonify({
            'chats': chat_list,
            'total_chats': len(chat_list)
        })
    except Exception as e:
        logger.error(f"History error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/web3/connect', methods=['POST'])
def connect_wallet():
    """Connect Web3 wallet."""
    try:
        # This would typically handle wallet connection
        # For now, just return connection status
        return jsonify({
            'connected': w3.is_connected(),
            'network': w3.eth.chain_id if w3.is_connected() else None
        })
    except Exception as e:
        logger.error(f"Web3 connect error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/web3/status', methods=['GET'])
def web3_status():
    """Get Web3 connection status."""
    try:
        return jsonify({
            'connected': w3.is_connected(),
            'chain_id': w3.eth.chain_id if w3.is_connected() else None,
            'block_number': w3.eth.block_number if w3.is_connected() else None
        })
    except Exception as e:
        return jsonify({
            'connected': False,
            'error': str(e)
        })

@app.route('/health')
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'web3_connected': w3.is_connected()
    })

if __name__ == '__main__':
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=settings.log_level == 'DEBUG'
    )