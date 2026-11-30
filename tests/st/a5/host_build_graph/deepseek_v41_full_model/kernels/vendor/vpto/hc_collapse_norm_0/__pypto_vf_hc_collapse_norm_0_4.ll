; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vdups.z.v64f32(float, <256 x i1>, i32)

declare void @llvm.hivm.mem.bar.vld.vst()

declare { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float>, <256 x i1>, i32, i32, i32)

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v128bf16(<128 x bfloat>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vsqrt.x.v64f32(<64 x float>, <256 x i1>)

declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf_hc_collapse_norm_0_4(ptr addrspace(6) %0, i64 %1) #0 {
  %3 = getelementptr float, ptr addrspace(6) %0, i64 38400
  %4 = getelementptr float, ptr addrspace(6) %0, i64 38432
  %5 = getelementptr bfloat, ptr addrspace(6) %0, i64 15360
  br label %6

6:                                                ; preds = %aivscope.latch, %2
  %7 = phi i64 [ %81, %aivscope.latch ], [ 0, %2 ]
  %8 = icmp slt i64 %7, 1
  br i1 %8, label %9, label %82

9:                                                ; preds = %6
  %10 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %11 = mul i64 %1, 4
  %12 = add i64 %11, 1
  %13 = add i64 %11, 2
  %14 = add i64 %11, 3
  %15 = mul i64 %11, 4
  %16 = getelementptr i8, ptr addrspace(6) %3, i64 %15
  %17 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %16, i32 0, i32 3, i32 0)
  %18 = mul i64 %12, 4
  %19 = getelementptr i8, ptr addrspace(6) %3, i64 %18
  %20 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %19, i32 0, i32 3, i32 0)
  %21 = mul i64 %13, 4
  %22 = getelementptr i8, ptr addrspace(6) %3, i64 %21
  %23 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %22, i32 0, i32 3, i32 0)
  %24 = mul i64 %14, 4
  %25 = getelementptr i8, ptr addrspace(6) %3, i64 %24
  %26 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %25, i32 0, i32 3, i32 0)
  %27 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 0.000000e+00, <256 x i1> %10, i32 1)
  call void @llvm.hivm.mem.bar.vld.vst()
  %28 = getelementptr float, ptr addrspace(6) %4, i64 0
  %29 = getelementptr float, ptr addrspace(6) %4, i64 5120
  %30 = getelementptr float, ptr addrspace(6) %4, i64 10240
  %31 = getelementptr float, ptr addrspace(6) %4, i64 15360
  %32 = getelementptr bfloat, ptr addrspace(6) %5, i64 0
  br label %33

33:                                               ; preds = %42, %9
  %34 = phi i16 [ %72, %42 ], [ 0, %9 ]
  %35 = phi <64 x float> [ %69, %42 ], [ %27, %9 ]
  %36 = phi ptr addrspace(6) [ %45, %42 ], [ %28, %9 ]
  %37 = phi ptr addrspace(6) [ %48, %42 ], [ %29, %9 ]
  %38 = phi ptr addrspace(6) [ %51, %42 ], [ %30, %9 ]
  %39 = phi ptr addrspace(6) [ %54, %42 ], [ %31, %9 ]
  %40 = phi ptr addrspace(6) [ %71, %42 ], [ %32, %9 ]
  %41 = icmp slt i16 %34, 80
  br i1 %41, label %42, label %73

42:                                               ; preds = %33
  %43 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %36, i32 256, i32 0, i32 1)
  %44 = extractvalue { <64 x float>, ptr addrspace(6) } %43, 0
  %45 = extractvalue { <64 x float>, ptr addrspace(6) } %43, 1
  %46 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %37, i32 256, i32 0, i32 1)
  %47 = extractvalue { <64 x float>, ptr addrspace(6) } %46, 0
  %48 = extractvalue { <64 x float>, ptr addrspace(6) } %46, 1
  %49 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %38, i32 256, i32 0, i32 1)
  %50 = extractvalue { <64 x float>, ptr addrspace(6) } %49, 0
  %51 = extractvalue { <64 x float>, ptr addrspace(6) } %49, 1
  %52 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %39, i32 256, i32 0, i32 1)
  %53 = extractvalue { <64 x float>, ptr addrspace(6) } %52, 0
  %54 = extractvalue { <64 x float>, ptr addrspace(6) } %52, 1
  %55 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %44, <64 x float> %17, <256 x i1> %10)
  %56 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %47, <64 x float> %20, <256 x i1> %10)
  %57 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %50, <64 x float> %23, <256 x i1> %10)
  %58 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %44, <64 x float> %44, <256 x i1> %10)
  %59 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %47, <64 x float> %47, <256 x i1> %10)
  %60 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %50, <64 x float> %50, <256 x i1> %10)
  %61 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %53, <64 x float> %26, <256 x i1> %10)
  %62 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %53, <64 x float> %53, <256 x i1> %10)
  %63 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %55, <64 x float> %56, <256 x i1> %10)
  %64 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %58, <64 x float> %59, <256 x i1> %10)
  %65 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %60, <64 x float> %62, <256 x i1> %10)
  %66 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %63, <64 x float> %57, <256 x i1> %10)
  %67 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %64, <64 x float> %65, <256 x i1> %10)
  %68 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %66, <64 x float> %61, <256 x i1> %10)
  %69 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %35, <64 x float> %67, <256 x i1> %10)
  %70 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %68, <256 x i1> %10, i32 0, i32 0, i32 0)
  %71 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v128bf16(<128 x bfloat> %70, ptr addrspace(6) %40, i32 128, i32 7, i32 1, <256 x i1> %10)
  %72 = add i16 %34, 1
  br label %33

73:                                               ; preds = %33
  %74 = call <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float> %35, <256 x i1> %10)
  %75 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 1.000000e+00, <256 x i1> %10, i32 1)
  %76 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %74, <256 x i1> %10, i32 1)
  %77 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %76, float 0x3F099999A0000000, <256 x i1> %10)
  %78 = call <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float> %77, float 0x3EB0C6F7A0000000, <256 x i1> %10)
  %79 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %75, <64 x float> %78, <256 x i1> %10)
  %80 = call <64 x float> @llvm.hivm.vsqrt.x.v64f32(<64 x float> %79, <256 x i1> %10)
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %80, ptr addrspace(6) %0, i32 0, i32 2, i32 0, <256 x i1> %10)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %73
  %81 = add i64 %7, 1
  br label %6, !llvm.loop !1

82:                                               ; preds = %6
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
