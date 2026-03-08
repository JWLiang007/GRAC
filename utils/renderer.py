import math
import os
import moderngl
import random
from objloader import Obj
from pyrr import Matrix44


import numpy as np
from PIL import Image
class Renderer(object):

    def __init__(self, obj_file,viewport=(299, 299)):

        super(Renderer, self).__init__()
        self.width, self.height = viewport

        # require OpenGL 330 core profile
        self.ctx = moderngl.create_context(standalone=True, backend='egl')
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.CULL_FACE)

        obj = Obj.open(obj_file) 

        self.fbo = self.ctx.framebuffer(
            self.ctx.renderbuffer(viewport, components=2, dtype='f4'),
            self.ctx.depth_renderbuffer(viewport)
        )

        # shader program
        self.prog = self.ctx.program(
            vertex_shader='''
                #version 330

                uniform mat4 mvp;

                in vec3 in_vert;
                in vec2 in_text;
                in vec3 in_norm;
                out vec2 v_text;
                out vec3 v_vert;
                out vec3 v_norm;
                void main() {
                    gl_Position = mvp * vec4(in_vert, 1.0f);
                    // UV coordinate starts from bottom left corner
                    // image coordinate starts from top left corner
                    // therefore we need to flip the V-axis
                    v_text = vec2(in_text.x, 1.0f - in_text.y);
                    v_vert = in_vert;
                    v_norm = in_norm;
                }
            ''',
            fragment_shader='''
                #version 330
                
                uniform vec3 Light;
                uniform vec3 Light_covt;
                uniform int type;
                uniform float rand_factor;
                
                in vec2 v_text;
                in vec3 v_vert;
                in vec3 v_norm;
                out vec2 f_color;
 
                void main() {
                    if (type == 0) {
                        f_color = vec2(v_text); 
                    }
                    else if (type == 1){
                        float lum = clamp(dot(normalize(Light - v_vert), normalize(v_norm)), 0.0, 1.0) * rand_factor + 0.2 ;
                        float cos = clamp(dot(normalize(Light - v_vert), normalize(v_norm)), 0.0, 1.0);
                        
                        // float lum = dot(normalize(v_norm), normalize(v_vert - Light));
                        // lum = acos(lum) / 3.14159265;
                        // lum = clamp(lum, 0.0, 1.0);
                        // lum = lum * lum;
                        // lum = smoothstep(0.0, 1.0, lum);
                        // lum *= smoothstep(0.0, 80.0, v_vert.z) * 0.3 + 0.7;
                        // lum = lum * rand_factor + 0.2;

                        f_color = vec2(lum, cos);
                    }
                    else if (type == 2){
                        float lum_covt =  0.5 * (clamp(dot(normalize(Light_covt - v_vert), normalize(v_norm)), 0.0, 1.0) * rand_factor + 0.2);
                        f_color = vec2(lum_covt, 0.f);
                    }
                }
            ''',
        )

        self.light = self.prog['Light']
        self.light_covt = self.prog['Light_covt']
        self.type= self.prog['type']
        self.rand_factor= self.prog['rand_factor']
        self.mvp = self.prog['mvp']
        self.vao = self.ctx.simple_vertex_array(
            self.prog,
            self.ctx.buffer(obj.pack('vx vy vz tx ty nx ny nz')),
            'in_vert', 'in_text','in_norm'
        )
        self.int_iter = iter(range(1000000))
  

    def set_parameters(self,
                       camera_distance=(700, 1000),
                       x_translation=(-200, 200),
                       y_translation=(-300, -100),
                       deflection=1.0):
        self._close, self._far = camera_distance
        self.x_low, self.x_high = x_translation
        self.y_low, self.y_high = y_translation
        self.deflection = deflection

    def rand_rotation_matrix(self,deflection=1.0):
        # alpha = np.random.random()
        alpha = ( next(self.int_iter) % 4 ) / 4
        theta = alpha * 2.0 * deflection * np.pi + np.pi /2
        st = np.sin(theta)
        ct = np.cos(theta)
        R = np.array(((ct,0, st), (0,1, 0), (-st,0, ct)))
        return R
    
    def create_look_at_matrix(self, r, theta, phi, target=np.array([0.0, 0.0, 0.0]), up=np.array([0.0, 1.0, 0.0])):
        # Convert spherical coordinates to Cartesian coordinates
        x = r * np.sin(phi) * np.cos(theta)
        y = r * np.cos(phi)
        z = r * np.sin(phi) * np.sin(theta)
        eye = np.array([x, y, z])


        look_at_matrix = Matrix44.look_at(
                        eye,
                        target,
                        up,
                    )
        '''The lookAt matrix transforms world coordinates to camera coordinates.
        It is defined by eye position, target center, and up direction.'''

        # # Create lookAt matrix with glm
        # eye_vec = glm.vec3(*eye)
        # target_vec = glm.vec3(*target)
        # up_vec = glm.vec3(*up)

        # look_at_matrix = glm.lookAt(eye_vec, target_vec, up_vec)
        return look_at_matrix


    def render(self, batch_size, do_transform=True, _path=None, cam_trans=None, tsl_y=0, sun_loc=None):
        self.ctx.clear(1.0, 1.0, 1.0)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.fbo.use()
        warp = []
        texture = np.empty(
            (batch_size, self.height, self.width, 2), dtype=np.float32)
        lum = np.empty(
            (batch_size, self.height, self.width), dtype=np.float32)
        cos = np.empty(
            (batch_size, self.height, self.width), dtype=np.float32)
        lum_covt = np.empty(
            (batch_size, self.height, self.width), dtype=np.float32)
        # r = (6 * self.deflection + random.uniform(0, 6) * self.deflection) 
        theta_base = random.random() 
        phi = np.clip(np.abs(np.random.normal(np.pi/3,0.3,1)), 1e-2, np.pi/2.2)[0] 
        # x_trans  = np.random.uniform(self.x_low, self.x_high) * self.deflection
        # y_trans = np.random.uniform(self.y_low, self.y_high) * self.deflection
        for i in range(batch_size):
            translation = Matrix44.from_translation((
                # x_trans,
                # y_trans,
                ### tmp 
                0,0,
                ###
                # 0.0
                
                ## for rauvc
                tsl_y
            ))
            # rotation = Matrix44.from_matrix33(
            #     self.rand_rotation_matrix(self.deflection)
            # )
            
            # theta = np.clip(np.abs(np.random.normal(0.9,0.3,1)),0,1)[0] * np.pi/2 
            # theta = theta * self.deflection + np.pi / 4 * (1 - self.deflection )  # for test
            # r = 600 + random.uniform(0, 600) * self.deflection
            # view = Matrix44.look_at(
            #     (0.0, r*math.cos(theta), r*math.sin(theta) ),
            #     (0.0, 0.0, 0.0),
            #     (0.0, 1.0, 0.0),
            # )
            
            # # Example parameters
            # r = 10.0            # distance
            # theta = np.pi / 4   # azimuth 45 degrees
            # phi = np.pi / 6     # elevation 30 degrees
            
            # view = self.create_look_at_matrix(r, (theta_base+i) * np.pi / 2 , phi )
            projection = Matrix44.perspective_projection(
                90.0,self.width / self.height, 0.01, 12000.0
            )
            ### tmp ###
            if _path is not None:
                data = np.load(_path)
                cam_trans = data['cam_trans']
            cam_trans = np.array(cam_trans[0])
            cam_trans[1] = -cam_trans[1]
            # cam_trans*=0.7
            view = Matrix44.look_at(
                                    cam_trans,
                                    np.array([0,0,0]),
                                    np.array([0,0,1]),
                                )
            #### end ####
            transform = projection * view * translation # * rotation
            if do_transform:
                self.mvp.write(transform.astype('f4').tobytes())
  
            alpha = random.uniform(-math.pi, math.pi) 
            # self.light.value = (6.0 * math.cos(alpha) , 6.0 * math.sin(alpha) , 8.0  )
            if sun_loc is not None:
                light_v = sun_loc[0] * 10
                light_v[0] = - light_v[0]
                
                light_covt = light_v.copy()
                light_covt[0] = - light_covt[0]
                light_covt[1] = - light_covt[1]
            else:
                light_v = np.array(cam_trans) * (1 + 0.2 * (np.random.rand(3) - 0.5))
                light_covt = light_v.copy()
            self.light.value =light_v.tolist()
            self.light_covt.value =light_covt.tolist()
            self.type.value = 0
            self.fbo.clear()
            self.vao.render()
            framebuffer = self.fbo.read(components=2, dtype='f4')
            texture[i] = np.frombuffer(framebuffer, dtype=np.float32).reshape(
                (self.height, self.width, 2))[::-1]

            self.type.value = 1
            self.rand_factor.value = random.uniform(1/2,2)
            # self.rand_factor.value = 1+ np.random.normal(0,0.2,1).clip(-0.5,1) -0.2
            self.fbo.clear()
            self.vao.render()
            framebuffer = self.fbo.read(components=2, dtype='f4')
            _buffer = np.frombuffer(framebuffer, dtype=np.float32).reshape(
                (self.height, self.width, 2))
            lum[i] = _buffer[::-1,:,0]
            cos[i] = _buffer[::-1,:,1]
            
            if sun_loc is not None :
                self.type.value = 2
                self.fbo.clear()
                self.vao.render()
                framebuffer = self.fbo.read(components=2, dtype='f4')
                _buffer_1 = np.frombuffer(framebuffer, dtype=np.float32).reshape(
                    (self.height, self.width, 2))
                lum_covt[i] = _buffer_1[::-1,:,0]
            else:
                lum_covt[i] = np.zeros((self.height, self.width))


        warp.append(texture)
        warp.append(lum)
        warp.append(cos)
        warp.append(lum_covt)
        return warp
