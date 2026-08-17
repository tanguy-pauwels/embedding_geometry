import path from 'node:path';
import {Config} from '@remotion/cli/config';

Config.setPublicDir(path.resolve(process.cwd(), '../../artifacts'));
Config.setOverwriteOutput(true);
Config.setVideoImageFormat('jpeg');
Config.setConcurrency('50%');
