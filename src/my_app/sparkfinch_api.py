from pickle import FALSE
import requests
import re
import json

class ChatAPI:
    def __init__(self, base_url, username, password):
        self.base_url = base_url
        self.username = username
        self.password = password
        self.session = None
        self.current_thread_id = None
    
    def _ensure_logged_in(self):
        """Ensure we have a valid session, login if needed"""
        if self.session is None:
            self.session = requests.Session()
            self.session.headers.update({
                'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'
            })
        
        if 'sessionid' not in self.session.cookies:
            return self._login()
        
        return True
    
    def _login(self):
        """Login and get session cookies"""
        login_url = f"{self.base_url}/login/"
        
        try:
            response = self.session.get(login_url)
            csrf_token = self.session.cookies.get('csrftoken')
            
            payload = {
                "username": self.username,
                "password": self.password,
                "csrfmiddlewaretoken": csrf_token
            }
            
            response = self.session.post(login_url, data=payload)
            
            if 'sessionid' in self.session.cookies:
                return True
            else:
                print(f"[ERROR] Login failed: {response.status_code}")
                return False
        except Exception as e:
            print(f"[ERROR] Login error: {e}")
            return False
    
    def send_message(self, message, date_filter="7", print_response=False):

        if not self._ensure_logged_in():
            return None

        url = f"{self.base_url}/app/universal-chat/api/stream/"
        csrf_token = self.session.cookies.get('csrftoken')

        payload = {
            "message": message,
            "date_filter": date_filter
        }

        if self.current_thread_id:
            payload["thread_id"] = self.current_thread_id

        headers = {
            'Content-Type': 'application/json',
            'X-CSRFToken': csrf_token,
            'Accept': 'text/event-stream, application/json'
        }
        print(payload)

        try:
            response = self.session.post(url, json=payload, headers=headers, stream=True)

            if response.status_code == 200:
                extracted_thread_id = None
                final_response = None

                for line in response.iter_lines():
                    if line:
                        decoded_line = line.decode('utf-8')

                        if print_response:
                            print(decoded_line)

                        # Extract thread_id from any line
                        thread_match = re.search(r'"thread_id"\s*:\s*"([a-f0-9\-]+)"', decoded_line)
                        if thread_match and not extracted_thread_id:
                            extracted_thread_id = thread_match.group(1)

                        # Look for the complete message with the final response
                        if decoded_line.startswith('data: ') and '"type": "complete"' in decoded_line:
                            try:
                                # Parse the JSON data
                                json_data = json.loads(decoded_line[6:])  # Remove 'data: ' prefix
                                if 'response' in json_data:
                                    final_response = json_data['response']
                            except json.JSONDecodeError:
                                continue

                if extracted_thread_id:
                    self.current_thread_id = extracted_thread_id

                print("SparkFinch Response: ", final_response)
                return final_response

            elif response.status_code == 403:
                self.session.cookies.clear()
                return self.send_message(message, date_filter, print_response)

            else:
                return None

        except Exception as e:
            return None
    
    def start_new_conversation(self):
        """Start a new conversation by clearing the current thread_id"""
        self.current_thread_id = None