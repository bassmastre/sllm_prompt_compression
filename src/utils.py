# src/utils.py

import yaml
import os
import re
from types import SimpleNamespace

def _resolve_and_convert_paths(config_part, root_config):
    """[수정] YAML 설정 내의 ${...} 변수를 해석하고, '_path'로 끝나는 키의 값을 절대경로로 변환"""
    
    # ${...} 변수 해석을 위한 내부 함수
    def _resolve_value(value, root):
        if not isinstance(value, str):
            return value
        
        matches = re.findall(r'\$\{(.*?)\}', value)
        for match in matches:
            keys = match.split('.')
            resolved_val = root
            for key in keys:
                resolved_val = resolved_val[key]
            value = value.replace(f'${{{match}}}', str(resolved_val))
        return value

    if isinstance(config_part, dict):
        # 딕셔너리의 모든 키-값을 순회
        for key, value in config_part.items():
            # 먼저 값 내부의 ${...} 변수부터 해석
            resolved_value = _resolve_value(value, root_config)
            
            # 키 이름이 '_path'로 끝나고, 값이 문자열인 경우 절대경로로 변환
            if key.endswith('_path') and isinstance(resolved_value, str):
                if not os.path.isabs(resolved_value):
                    # normpath로 슬래시/역슬래시 문제를 해결하고 절대경로 생성
                    resolved_value = os.path.normpath(os.path.join(root_config['paths']['base_dir'], resolved_value))
            
            # 재귀적으로 하위 구조 처리
            config_part[key] = _resolve_and_convert_paths(resolved_value, root_config)

    elif isinstance(config_part, list):
        for i, item in enumerate(config_part):
            config_part[i] = _resolve_and_convert_paths(item, root_config)
            
    return config_part


def _dict_to_namespace(d):
    """딕셔너리를 점(.)으로 접근 가능한 객체(Namespace)로 재귀적으로 변환"""
    if isinstance(d, list):
        return [_dict_to_namespace(item) for item in d]
    if isinstance(d, dict):
        for k, v in d.items():
            d[k] = _dict_to_namespace(v)
        return SimpleNamespace(**d)
    return d

def load_config(config_path='config.yaml'):
    """YAML 설정 파일을 로드하고, 모든 경로를 절대 경로로 변환하는 최종 함수"""
    if not os.path.isabs(config_path):
        # main.py가 실행되는 위치를 기준으로 config.yaml의 절대경로를 찾음
        base_dir = os.getcwd() 
        config_path = os.path.join(base_dir, config_path)

    with open(config_path, 'r', encoding='utf-8') as f:
        config_dict = yaml.safe_load(f)
    
    # 프로젝트 루트 디렉토리를 config.yaml이 위치한 폴더로 설정
    project_root = os.path.dirname(config_path)
    config_dict['paths']['base_dir'] = project_root
    
    config_dict = _resolve_and_convert_paths(config_dict, config_dict)
    return _dict_to_namespace(config_dict)