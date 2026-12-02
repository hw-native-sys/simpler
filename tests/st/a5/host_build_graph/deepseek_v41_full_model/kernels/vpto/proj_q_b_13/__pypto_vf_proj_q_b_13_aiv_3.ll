; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6), i32, i32, i32)

declare { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare { <64 x float>, <64 x float> } @llvm.hivm.vintlv.v64f32(<64 x float>, <64 x float>)

declare <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float>, <256 x i1>, i32, i32, i32)

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v128bf16(<128 x bfloat>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf_proj_q_b_13_aiv_3(ptr addrspace(6) %0) #0 {
  %2 = getelementptr float, ptr addrspace(6) %0, i64 2560
  %3 = getelementptr float, ptr addrspace(6) %0, i64 5120
  %4 = getelementptr bfloat, ptr addrspace(6) %0, i64 15360
  br label %5

5:                                                ; preds = %aivscope.latch, %1
  %6 = phi i64 [ %51, %aivscope.latch ], [ 0, %1 ]
  %7 = icmp slt i64 %6, 1
  br i1 %7, label %8, label %52

8:                                                ; preds = %5
  %9 = getelementptr float, ptr addrspace(6) %2, i64 0
  %10 = getelementptr float, ptr addrspace(6) %3, i64 0
  %11 = getelementptr bfloat, ptr addrspace(6) %4, i64 0
  %12 = getelementptr bfloat, ptr addrspace(6) %0, i64 0
  %13 = getelementptr bfloat, ptr addrspace(6) %0, i64 64
  %14 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %15 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  br label %16

16:                                               ; preds = %24, %8
  %17 = phi i16 [ %49, %24 ], [ 0, %8 ]
  %18 = phi ptr addrspace(6) [ %30, %24 ], [ %9, %8 ]
  %19 = phi ptr addrspace(6) [ %33, %24 ], [ %10, %8 ]
  %20 = phi ptr addrspace(6) [ %27, %24 ], [ %11, %8 ]
  %21 = phi ptr addrspace(6) [ %47, %24 ], [ %12, %8 ]
  %22 = phi ptr addrspace(6) [ %48, %24 ], [ %13, %8 ]
  %23 = icmp slt i16 %17, 40
  br i1 %23, label %24, label %50

24:                                               ; preds = %16
  %25 = call { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6) %20, i32 256, i32 0, i32 1)
  %26 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %25, 0
  %27 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %25, 1
  %28 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %18, i32 256, i32 0, i32 1)
  %29 = extractvalue { <64 x float>, ptr addrspace(6) } %28, 0
  %30 = extractvalue { <64 x float>, ptr addrspace(6) } %28, 1
  %31 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %19, i32 256, i32 0, i32 1)
  %32 = extractvalue { <64 x float>, ptr addrspace(6) } %31, 0
  %33 = extractvalue { <64 x float>, ptr addrspace(6) } %31, 1
  %34 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %26, <256 x i1> %15, i32 0)
  %35 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %26, <256 x i1> %15, i32 1)
  %36 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %34, <64 x float> %29, <256 x i1> %14)
  %37 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %34, <64 x float> %32, <256 x i1> %14)
  %38 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %35, <64 x float> %32, <256 x i1> %14)
  %39 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %35, <64 x float> %29, <256 x i1> %14)
  %40 = call <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float> %36, <64 x float> %38, <256 x i1> %14)
  %41 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %37, <64 x float> %39, <256 x i1> %14)
  %42 = call { <64 x float>, <64 x float> } @llvm.hivm.vintlv.v64f32(<64 x float> %40, <64 x float> %41)
  %43 = extractvalue { <64 x float>, <64 x float> } %42, 0
  %44 = extractvalue { <64 x float>, <64 x float> } %42, 1
  %45 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %43, <256 x i1> %14, i32 0, i32 0, i32 0)
  %46 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %44, <256 x i1> %14, i32 0, i32 0, i32 0)
  %47 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v128bf16(<128 x bfloat> %45, ptr addrspace(6) %21, i32 256, i32 7, i32 1, <256 x i1> %14)
  %48 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v128bf16(<128 x bfloat> %46, ptr addrspace(6) %22, i32 256, i32 7, i32 1, <256 x i1> %14)
  %49 = add i16 %17, 1
  br label %16

50:                                               ; preds = %16
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %50
  %51 = add i64 %6, 1
  br label %5, !llvm.loop !1

52:                                               ; preds = %5
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
