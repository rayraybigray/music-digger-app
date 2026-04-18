import streamlit as st
import librosa
import soundfile as sf
from transformers import pipeline
from openai import OpenAI
import os

# 1. 페이지 기본 설정 (HTML 짤 필요 없이 UI 구성)
st.set_page_config(page_title="My Music Digger", page_icon="🎧")
st.title("🎧 MP3 장르 분석 & 디깅 프롬프트 생성기")
st.write("MP3 파일을 업로드하면 딥러닝이 장르를 분석하고, 디깅하기 좋은 검색어를 추천해 줍니다.")

# OpenAI API 키 설정
# 실제 서비스 시에는 st.secrets 나 환경변수를 쓰는 것이 안전합니다.
client = OpenAI(api_key=st.secrets["OPENAI_API_KEY"])

# 2. Hugging Face 딥러닝 모델 로드 (캐싱하여 매번 로드하지 않게 함)
@st.cache_resource
def load_audio_model():
    # 음악 장르 분류에 특화된 가벼운 사전학습 모델
    return pipeline("audio-classification", model="dima806/music_genres_classification")


classifier = load_audio_model()

# 3. MP3 파일 업로드 UI 생성
uploaded_file = st.file_uploader("MP3 파일을 여기에 드래그 앤 드롭하세요", type=['mp3', 'wav'])

if uploaded_file is not None:
    st.audio(uploaded_file, format='audio/mp3')
    
    with st.spinner('딥러닝 모델이 음원의 파형을 분석 중입니다... (최초 실행 시 모델 다운로드로 시간이 걸릴 수 있습니다)'):
        # 4. 오디오 파일 읽기 및 전처리
        # librosa로 16kHz 모노로 변환하여 모델이 인식하기 좋게 만듭니다.
        y, sr = librosa.load(uploaded_file, sr=16000, mono=True, duration=30.0) # 앞 30초만 분석
        
        # 5. 장르 추론 (Classification)
        results = classifier(y)
        
        st.subheader("📊 오디오 분석 결과")
        # 상위 3개 장르와 확률값 추출
        genres_text = ""
        for res in results[:3]:
            st.write(f"- **{res['label'].capitalize()}**: {round(res['score'] * 100, 2)}%")
            genres_text += f"{res['label']} ({round(res['score'] * 100, 2)}%), "

    with st.spinner('분석된 장르를 바탕으로 맞춤형 검색어를 생성 중입니다...'):
        # 6. LLM을 통한 검색어(Prompt) 도출
        system_prompt = f"""
        너는 음악 프로듀서이자 디제이야. 
        사용자의 음원 분석 결과, 다음 장르들이 섞여 있어: {genres_text}
        
        이 음원과 비슷한 느낌의 샘플팩, 타입 비트(Type Beat), 혹은 레퍼런스 곡을 
        YouTube나 SoundCloud에서 찾으려고 해.
        검색창에 그대로 복사해서 붙여넣을 수 있는 '영어 검색어(Search Query)' 5가지를 추천해 줘.
        단순한 장르 이름 말고, 악기 질감, BPM, 무드 등을 조합한 트렌디한 검색어여야 해.
        """

        response = client.chat.completions.create(
            model="gpt-4o-mini", # 가성비가 좋은 모델 사용
            messages=[
                {"role": "system", "content": "You are a professional music digger."},
                {"role": "user", "content": system_prompt}
            ]
        )
        
        search_queries = response.choices[0].message.content
        
        st.subheader("🔍 추천 디깅 검색어")
        st.info(search_queries)

        st.success("분석이 완료되었습니다! 위 검색어를 유튜브에 복사해 보세요.")