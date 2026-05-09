from moviepy.editor import *
from tqdm import tqdm
from transformers import Wav2Vec2Processor, Wav2Vec2Model
import os
import argparse
import pickle
import librosa
import torch

__all__ = ['AudioFeature']

def parse_arguments():
    parser = argparse.ArgumentParser()
    # 修改为你的实际视频路径
    parser.add_argument('--raw_video_path', type=str, default='/data/gongweiyin/data/MIntRec2.0/raw_data', help="原始视频文件夹路径")
    parser.add_argument('--audio_data_path', type=str, default='/data/gongweiyin/gwy/Qwen2.5/MIntRec/audio_data', help="音频数据根目录")
    parser.add_argument('--raw_audio_path', type=str, default='/data/gongweiyin/gwy/Qwen2.5/MIntRec/audio_data', help="提取的wav存储目录名")
    parser.add_argument("--audio_feats_path", type=str, default='/data/gongweiyin/gwy/Qwen2.5/MIntRec/audio_feats.pkl', help="特征保存文件名")
    args = parser.parse_args()
    return args

class AudioFeature:
    def __init__(self, args):
        # 1. 初始化模型
        print("Loading Wav2Vec2 Model...")
        self.processor = Wav2Vec2Processor.from_pretrained("/data/gongweiyin/mode/facebook/wav2vec2-base-960h")
        self.model = Wav2Vec2Model.from_pretrained("/data/gongweiyin/mode/facebook/wav2vec2-base-960h")
        self.device = torch.device("cuda:3" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        
        # 2. 提取音频
        # self.__get_raw_audio(args)
    
        # 3. 生成并保存特征
        audio_feats = self.__gen_feats_from_audio(args, use_wav2vec2=True)
        self.__save_audio_feats(args, audio_feats)

    def __get_raw_audio(self, args):
        """
        遍历视频文件夹，提取音频并保存为 .wav
        """
        output_dir = os.path.join(args.audio_data_path, args.raw_audio_path)
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)       
        
        # 获取目录下所有视频文件
        video_files = [f for f in os.listdir(args.raw_video_path) if f.endswith(('.mp4', '.avi', '.mkv', '.mov'))]
        
        for video_name in tqdm(video_files, desc='Extracting Audio'):
            video_path = os.path.join(args.raw_video_path, video_name)
            audio_name = os.path.splitext(video_name)[0] + ".wav"
            audio_output_path = os.path.join(output_dir, audio_name)

            if os.path.exists(audio_output_path):
                continue

            try:
                video = VideoFileClip(video_path)
                if video.audio is not None:
                    video.audio.write_audiofile(audio_output_path, logger=None) # 关闭默认日志避免刷屏
                video.close() # 必须关闭，否则会导致内存泄漏或文件占用
            except Exception as e:
                print(f"Error processing {video_name}: {e}")

    def __gen_feats_from_audio(self, args, use_wav2vec2=False):
        """
        读取提取好的音频，通过预训练模型提取特征
        """
        audio_feats = {}
        raw_audio_dir = os.path.join(args.audio_data_path, args.raw_audio_path)
        audio_files = [f for f in os.listdir(raw_audio_dir) if f.endswith('.wav')]

        for audio_file in tqdm(audio_files, desc='Generating Features'):
            audio_id = os.path.splitext(audio_file)[0]
            read_file_path = os.path.join(raw_audio_dir, audio_file)
            
            try:
                if use_wav2vec2:
                    feats = self.__process_audio(read_file_path)
                    audio_feats[audio_id] = feats.cpu().numpy() # 转为numpy节省显存并方便持久化
                else:
                    # 如果需要MFCC可以在此扩展
                    pass
            except Exception as e:
                print(f"Error extracting features for {audio_file}: {e}")

        return audio_feats

    def __process_audio(self, read_file_path):
        # 加载音频
        y, sr = librosa.load(read_file_path, sr=16000)
        # 预处理
        input_values = self.processor(y, sampling_rate=sr, return_tensors="pt").input_values
        input_values = input_values.to(self.device)
        
        # 提取特征
        with torch.no_grad():
            outputs = self.model(input_values)
            # 这里的 last_hidden_state 形状是 [1, sequence_length, hidden_size]
            # 根据需求，你可以取均值或者保留序列
            feats = outputs.last_hidden_state.squeeze(0)
        
        return feats

    def __save_audio_feats(self, args, audio_feats):
        audio_feats_path = os.path.join(args.audio_data_path, args.audio_feats_path)
        with open(audio_feats_path, 'wb') as f:
            pickle.dump(audio_feats, f)
        print(f"Features saved to {audio_feats_path}")

if __name__ == '__main__':
    args = parse_arguments()
    audio_data = AudioFeature(args)